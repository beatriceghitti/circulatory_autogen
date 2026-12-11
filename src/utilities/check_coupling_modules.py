"""
Check the module library for 0d modules that cannot be coupled to 1d vessels at some of their vessel_ports (section 16.4
of the design document of the mass-conservative 1D-0D coupling), without generating any model.

At each 1d-0d connection, the 1d solver imposes a relation between the pressure and the flow, from the values that the
0d module sends at that connection, and returns one value to the module (section 1.4 of the document). The C++ generator
(analyse_coupling_connections() in src/generators/CVSCppGenerator.py) stops the generation when a value sent at a
connection depends, without a state in between, on a value received at another connection: the 1d solver would have to
solve the two connections together. This script finds, from the CellML equations of each module:
1. the pairs of vessel_ports of one module that cannot both be on 1d vessels: the value sent at one depends on the value
   received at the other. Example: split_junction vv, whose pressure u_d, sent at both exits, contains the flows received
   at both exits through its viscous term (aortic_bif_hybrid_config4);
2. the vessel_ports that cannot be on a 1d vessel at all: the value sent depends on the value received at the same port,
   but not affinely, or through a conditional expression (piecewise), which the generator cannot analyse; or the
   resistance of the FV_resistance_port depends on a received value;
3. the pairs of modules that could carry such a dependence from one 1d vessel to another, through the vessel_ports that
   connect them (a chain of 0d modules). Longer chains need such a pair at every step;
4. the port types other than vessel_port through which such a dependence could pass from one module to another.
For the modules of src/generators/resources, 2, 3 and 4 are empty: a configuration fails only when one module has both
ports of a pair of 1 on 1d vessels.

Rules followed, as in the generator:
- module configurations: the .json files of src/generators/resources, module_config_user and the external modules
  directory, if given. The CellML component of an entry (its module_type) is searched by name in all the
  *modules.cellml files of these directories (CVSCellMLGenerator);
- at a vessel_port [flow, pressure] of the entrance or exit side, the BC_type letter of that side gives what is
  exchanged: v, the module receives the flow and sends the pressure; p, it receives the pressure and sends the flow
  (coupled_variables_1d0d() in src/generators/coupling_ports_1d0d.py). The ports of a multi_port side, and those of a
  side whose letter is neither v nor p (e.g. the inlet and outlet modules, nn), are skipped: the generator refuses to
  couple them;
- a sent value depends on a received value when a chain of algebraic equations links them. States and constants break
  the chain (split_variables_at_coupling_exchange() in CVSCppGenerator.py);
- a value sent at a port may depend on the value received at the same port, if affinely, with a coefficient that does
  not depend on it (kinds 1 and 3 of section 1.4);
- modules are connected through ports of the same port_type.
Listed at the end: the entries whose component was not found, the equations whose left-hand side is neither a variable
nor a derivative (not analysed), and the modules with an algebraic loop inside them, whose ports are not analysed:
libCellML does not make an ODE model of them, so the C++ generator stops on any model that uses them.

Usage:
    python check_coupling_modules.py [--external-modules-dir <dir>] [--all]
With --all, the ports of every module with vessel_ports are also printed, with the received values that each sent
value depends on. Needs sympy.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import sympy as sp

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LIBRARY_DIRS = [os.path.join(ROOT_DIR, 'src', 'generators', 'resources'), os.path.join(ROOT_DIR, 'module_config_user')]
CONDITIONAL_OPERATORS = {'piecewise', 'gt', 'lt', 'geq', 'leq', 'eq', 'neq', 'and', 'or', 'xor', 'not'}
NAME = "check_coupling_modules"


def _shown(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT_DIR) if path.startswith(ROOT_DIR + os.sep) else path


def _tag(element):
    return element.tag.rsplit('}', 1)[-1]


def _names(element):
    """Names of the variables (ci) in a MathML element."""
    return {e.text.strip() for e in element.iter() if _tag(e) == 'ci'}


def _has_conditional(element):
    return any(_tag(e) in CONDITIONAL_OPERATORS for e in element.iter())


class UnsupportedMathML(Exception):
    pass


def mathml_to_sympy(element):
    """sympy expression of a MathML element of a CellML module (the operators these modules use)."""
    tag = _tag(element)
    if tag == 'ci':
        return sp.Symbol(element.text.strip())
    if tag == 'cn':
        parts = [p.strip() for p in element.itertext() if p.strip()]
        if element.get('type') == 'e-notation':
            return sp.nsimplify(sp.Float(parts[0])) * sp.Integer(10) ** int(parts[1])
        return sp.nsimplify(sp.Float(parts[0])) if any(c in parts[0] for c in '.eE') else sp.Integer(int(parts[0]))
    constants = {'pi': sp.pi, 'exponentiale': sp.E, 'true': sp.true, 'false': sp.false, 'infinity': sp.oo}
    if tag in constants:
        return constants[tag]
    if tag == 'piecewise':
        pieces = []
        for child in element:
            if _tag(child) == 'piece':
                pieces.append((mathml_to_sympy(child[0]), mathml_to_sympy(child[1])))
            elif _tag(child) == 'otherwise':
                pieces.append((mathml_to_sympy(child[0]), True))
        return sp.Piecewise(*pieces)
    if tag != 'apply':
        raise UnsupportedMathML(tag)
    op = _tag(element[0])
    qualifiers = {_tag(c): c for c in element[1:] if _tag(c) in ('bvar', 'degree', 'logbase')}
    a = [mathml_to_sympy(c) for c in element[1:] if _tag(c) not in ('bvar', 'degree', 'logbase')]
    n_ary = {'plus': sp.Add, 'times': sp.Mul, 'max': sp.Max, 'min': sp.Min, 'and': sp.And, 'or': sp.Or}
    unary = {'exp': sp.exp, 'ln': sp.log, 'abs': sp.Abs, 'floor': sp.floor, 'ceiling': sp.ceiling, 'not': sp.Not,
             'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan, 'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
             'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan}
    relations = {'gt': sp.Gt, 'lt': sp.Lt, 'geq': sp.Ge, 'leq': sp.Le, 'eq': sp.Eq, 'neq': sp.Ne}
    if op in n_ary:
        return n_ary[op](*a)
    if op in unary:
        return unary[op](a[0])
    if op in relations:
        return relations[op](a[0], a[1])
    if op == 'minus':
        return -a[0] if len(a) == 1 else a[0] - a[1]
    if op == 'divide':
        return a[0] / a[1]
    if op == 'power':
        return a[0] ** a[1]
    if op == 'root':
        degree = mathml_to_sympy(qualifiers['degree'][0]) if 'degree' in qualifiers else 2
        return a[0] ** (sp.Integer(1) / degree)
    if op == 'log':
        base = mathml_to_sympy(qualifiers['logbase'][0]) if 'logbase' in qualifiers else 10
        return sp.log(a[0], base)
    if op == 'rem':
        return sp.Mod(a[0], a[1])
    raise UnsupportedMathML(op)


class ModuleEquations:
    """Equations of a CellML component: rates of the states, algebraic definitions, and the other equations."""

    def __init__(self, component):
        self.states = {}     # state -> MathML of its rate
        self.algebraic = {}  # variable -> MathML of its definition
        self.problems = []
        for math in [c for c in component if _tag(c) == 'math']:
            for equation in [c for c in math if _tag(c) == 'apply' and _tag(c[0]) == 'eq']:
                lhs, rhs = equation[1], equation[2]
                if _tag(lhs) == 'apply' and _tag(lhs[0]) == 'diff':
                    self.states[[c for c in lhs[1:] if _tag(c) == 'ci'][0].text.strip()] = rhs
                elif _tag(lhs) == 'ci':
                    name = lhs.text.strip()
                    if name in self.algebraic:
                        self.problems.append(f"{name} is defined by several equations: only the first is used")
                    else:
                        self.algebraic[name] = rhs
                else:
                    self.problems.append(f"equation not analysed (its left-hand side is not a variable): "
                                         f"{sorted(_names(lhs))} = {sorted(_names(rhs))}")
        self._leaves = {}
        # variables in an algebraic loop: each depends on itself through algebraic equations
        self.loops = sorted(x for x in self.algebraic if self._reaches_itself(x))

    def _reaches_itself(self, start):
        seen, stack = set(), [y for y in _names(self.algebraic[start]) if y in self.algebraic]
        while stack:
            name = stack.pop()
            if name == start:
                return True
            if name not in seen:
                seen.add(name)
                stack.extend(y for y in _names(self.algebraic[name]) if y in self.algebraic)
        return False

    def leaves(self, name, _stack=()):
        """The variables without an algebraic definition, states excluded, that name depends on through algebraic
        equations (name itself if it has no algebraic definition and is not a state)."""
        if name in self.states:
            return frozenset()
        if name not in self.algebraic:
            return frozenset([name])
        if name in self._leaves:
            return self._leaves[name]
        if name in _stack:  # algebraic loop (self.loops)
            return frozenset()
        result = frozenset().union(*[self.leaves(y, _stack + (name,)) for y in _names(self.algebraic[name])])
        self._leaves[name] = result
        return result


def read_components(directories):
    """Component name -> (file, element) for the *modules.cellml files of the directories (first one found)."""
    components = {}
    for directory in directories:
        for filename in sorted(os.listdir(directory)):
            if not filename.endswith('modules.cellml'):
                continue
            path = os.path.join(directory, filename)
            try:
                root = ET.parse(path).getroot()
            except ET.ParseError as e:
                print(f"{NAME} :: WARNING: {path} could not be read ({e}): its components are not checked")
                continue
            for element in root.iter():
                if _tag(element) == 'component':
                    components.setdefault(element.get('name'), (path, element))
    return components


def read_entries(directories):
    """(configuration file, entry) for the module configurations of the directories with module_format cellml."""
    entries = []
    for directory in directories:
        for filename in sorted(os.listdir(directory)):
            if filename.endswith('.json'):
                with open(os.path.join(directory, filename)) as f:
                    for entry in json.load(f):
                        if entry.get('module_format') == 'cellml':
                            entries.append((os.path.join(directory, filename), entry))
    return entries


def vessel_ports(entry):
    """The vessel_ports of the entrance and exit sides, with what each exchanges with a 1d vessel."""
    ports = []
    for side_index, side in enumerate(('entrance', 'exit')):
        side_ports = entry.get(side + '_ports', [])
        vessel = [p for p in side_ports if p['port_type'] == 'vessel_port']
        resistance = [p for p in side_ports if p['port_type'] == 'FV_resistance_port']
        bc = entry['BC_type'][side_index] if len(entry['BC_type']) > side_index else None
        for k, port in enumerate(vessel):
            names = port['variables']
            couplable = bc in ('v', 'p') and len(names) >= 2 and port.get('multi_port') not in (True, 'True')
            ports.append({
                'label': f"{side} {k + 1}" if len(vessel) > 1 else side,
                'side': side, 'bc': bc, 'couplable': couplable,
                'multi_port': port.get('multi_port') in (True, 'True'),
                'received': (names[0] if bc == 'v' else names[1]) if couplable else None,
                'sent': (names[1] if bc == 'v' else names[0]) if couplable else None,
                'resistance': resistance[k]['variables'][0] if couplable and bc == 'v' and len(resistance) == len(vessel)
                else None})
    return ports


def analyse_entry(entry, equations):
    """Dependences between the values a module sends and receives at its vessel_ports."""
    ports = vessel_ports(entry)
    result = {'ports': ports, 'pairs': [], 'alone': [], 'depends': {}, 'problems': list(equations.problems),
              'sent_states': {p['sent'] for p in ports if p['couplable'] and p['sent'] in equations.states}}
    if equations.loops:
        result['problems'].append(f"algebraic loop inside the module, through {', '.join(equations.loops)}: libCellML "
                                  "does not make an ODE model of it, so the C++ generator stops on any model that uses "
                                  "it; its ports are not analysed")
        return result
    received = {p['received'] for p in ports if p['couplable']}
    for p in ports:
        if p['couplable'] and (p['received'] in equations.algebraic or p['received'] in equations.states):
            result['problems'].append(f"it computes {p['received']}, which it receives at its {p['label']}")
        if p['couplable'] and p['sent'] not in equations.algebraic and p['sent'] not in equations.states:
            result['problems'].append(f"it does not compute {p['sent']}, which it sends at its {p['label']}")

    # expressions in the states, constants and received values; variables that do not depend on a received value are
    # kept as symbols, so that the coefficients read in the module's own variables
    expressions = {}

    def expression(name):
        if name in received or name in equations.states or name not in equations.algebraic \
                or not (equations.leaves(name) & received):
            return sp.Symbol(name)
        if name not in expressions:
            rhs = equations.algebraic[name]
            expressions[name] = mathml_to_sympy(rhs).xreplace(
                {sp.Symbol(y): expression(y) for y in _names(rhs) if y != name})
        return expressions[name]

    def coefficient(sent, r):
        try:
            c = sp.diff(expression(sent), sp.Symbol(r))
            if c.has(sp.Symbol(r)):
                c = sp.simplify(c)
            return c
        except (UnsupportedMathML, TypeError, ValueError, RecursionError) as e:
            return f"not analysed: {type(e).__name__} {e}"

    def has_conditional_on(sent, r):
        # the generator analyses the lines of the variables that depend on r and that the sent value needs; it
        # cannot analyse a conditional expression there
        seen, stack = set(), [sent]
        while stack:
            name = stack.pop()
            if name in seen or name not in equations.algebraic or r not in equations.leaves(name):
                continue
            seen.add(name)
            if _has_conditional(equations.algebraic[name]):
                return True
            stack.extend(_names(equations.algebraic[name]))
        return False

    for i, pi in enumerate(ports):
        if not pi['couplable'] or pi['sent'] in equations.states or pi['sent'] in received:
            continue
        depends = equations.leaves(pi['sent']) & received
        result['depends'][i] = {}
        for j, pj in enumerate(ports):
            if not pj['couplable'] or pj['received'] not in depends:
                continue
            if has_conditional_on(pi['sent'], pj['received']):
                c = "conditional expression (piecewise)"
            else:
                c = coefficient(pi['sent'], pj['received'])
            result['depends'][i][j] = c
            if j != i:
                result['pairs'].append((i, j, c))
            elif isinstance(c, str):
                result['alone'].append((i, f"{pi['sent']} depends on {pj['received']} through an expression that the "
                                           f"generator cannot analyse: {c}"))
            elif c.has(sp.Symbol(pj['received'])):
                result['alone'].append((i, f"{pi['sent']} depends nonlinearly on {pj['received']}"))
    for i, pi in enumerate(ports):
        if pi['resistance'] is not None:
            for j, pj in enumerate(ports):
                if pj['couplable'] and pj['received'] in equations.leaves(pi['resistance']):
                    message = f"the resistance {pi['resistance']} of its FV_resistance_port depends on {pj['received']}"
                    if j == i:
                        result['alone'].append((i, message))
                    else:
                        result['pairs'].append((i, j, message))
    return result


def port_type_paths(analysed):
    """Paths through port types other than vessel_port from a value received from a 1d vessel to a value sent to one.

    analysed: (entry, equations) for every entry whose component was found.
    Returns a list of paths, each a list of (port type, example module)."""
    starts = {}    # port type -> module: an output there depends on a received value of a vessel_port
    ends = {}      # port type -> module: an input there enters a value sent at a vessel_port
    edges = {}     # (input port type, output port type) -> module that passes one to the other without a state
    for entry, equations in analysed:
        ports = vessel_ports(entry)
        received = {p['received'] for p in ports if p['couplable']}
        sent = {p['sent'] for p in ports if p['couplable']} | {p['resistance'] for p in ports if p['resistance']}
        module = f"{entry['vessel_type']} {entry['BC_type']}"
        other_ports = [p for side in ('entrance_ports', 'exit_ports', 'general_ports') for p in entry.get(side, [])
                       if p['port_type'] not in ('vessel_port', 'FV_resistance_port')]
        inputs = {}
        for port in other_ports:
            for name in port['variables']:
                if name not in equations.algebraic and name not in equations.states:
                    inputs.setdefault(name, set()).add(port['port_type'])
        for name in sent:
            for leaf in equations.leaves(name) if name in equations.algebraic else ():
                for port_type in inputs.get(leaf, ()):
                    ends.setdefault(port_type, module)
        for port in other_ports:
            for name in port['variables']:
                if name not in equations.algebraic:
                    continue
                leaves = equations.leaves(name)
                if leaves & received:
                    starts.setdefault(port['port_type'], module)
                for leaf in leaves:
                    for port_type in inputs.get(leaf, ()):
                        edges.setdefault((port_type, port['port_type']), module)
    paths = []
    for start, module in starts.items():
        queue, seen = [[(start, module)]], {start}
        while queue:
            path = queue.pop(0)
            if path[-1][0] in ends:
                paths.append(path + [(None, ends[path[-1][0]])])
            for (a, b), via in edges.items():
                if a == path[-1][0] and b not in seen:
                    seen.add(b)
                    queue.append(path + [(b, via)])
    return paths


def main():
    parser = argparse.ArgumentParser(description="Check which 0d modules cannot be coupled to 1d vessels at some of "
                                                 "their vessel_ports")
    parser.add_argument('--external-modules-dir', default=None,
                        help="directory of external modules (external_modules_dir of user_inputs.yaml), also checked")
    parser.add_argument('--all', action='store_true',
                        help="also print the ports of every module with vessel_ports and their dependences")
    args = parser.parse_args()
    directories = LIBRARY_DIRS + ([os.path.abspath(args.external_modules_dir)] if args.external_modules_dir else [])

    components = read_components(directories)
    analysed, results, not_found = [], [], []
    for config_file, entry in read_entries(directories):
        found = components.get(entry.get('module_type'))
        if found is None:
            if vessel_ports(entry):
                not_found.append((config_file, entry))
            continue
        equations = ModuleEquations(found[1])
        analysed.append((entry, equations))
        if vessel_ports(entry):
            results.append((config_file, entry, found[0], analyse_entry(entry, equations)))

    def module_name(config_file, entry):
        return (f"{entry['vessel_type']} {entry['BC_type']} ({entry['module_type']}; "
                f"{_shown(config_file)})")

    def describe(result, i, j, c):
        pi, pj = result['ports'][i], result['ports'][j]
        if isinstance(c, str) and c.startswith('the resistance'):
            return f"{pi['label']}: {c}"
        return f"{pi['sent']} sent at its {pi['label']} depends on {pj['received']} received at its {pj['label']}" + \
            (f" (coefficient {c})" if not isinstance(c, str) else f" ({c})")

    print(f"{NAME} :: {len(results)} module configurations with vessel_ports, from "
          f"{', '.join(_shown(d) for d in directories)}; "
          f"{len(not_found)} without a CellML component (end of the report).")

    print("\n1. Pairs of vessel_ports of one module that cannot both be on 1d vessels: the value sent at one depends on "
          "the value received at the other.")
    failing = [(cf, e, r) for cf, e, _, r in results if r['pairs']]
    for config_file, entry, result in failing:
        pairs = sorted({tuple(sorted((i, j))) for i, j, _ in result['pairs']})
        labels = '; '.join(f"{result['ports'][i]['label']} and {result['ports'][j]['label']}" for i, j in pairs)
        print(f"  {module_name(config_file, entry)}: {labels}")
        for i, j, c in result['pairs']:
            print(f"      {describe(result, i, j, c)}")
    print(f"  {len(failing)} module configurations." if failing else "  None.")

    print("\n2. vessel_ports that cannot be on a 1d vessel at all.")
    alone = [(cf, e, r) for cf, e, _, r in results if r['alone']]
    for config_file, entry, result in alone:
        print(f"  {module_name(config_file, entry)}")
        for i, message in result['alone']:
            print(f"      {result['ports'][i]['label']}: {message}")
    print(f"  {len(alone)} module configurations." if alone else "  None.")

    print("\n3. Pairs of modules that could carry the dependence of 1 from one 1d vessel to another, through the "
          "vessel_ports that connect them (in at least one direction).")
    # module A: value sent at port i (1d) depends on the value received at port j, from module B at its port k; the
    # value B sends at k depends on the value B receives at its port l (1d). B's port k is on the other side and
    # exchanges the other variable: A receives a flow at j (letter v) and B sends it at k (letter p), or the reverse.
    partners = {}
    for cf_a, entry_a, _, result_a in results:
        for i, j, _ in result_a['pairs']:
            pj = result_a['ports'][j]
            for cf_b, entry_b, _, result_b in results:
                for k, l, _ in result_b['pairs']:
                    pk = result_b['ports'][k]
                    if pk['side'] != pj['side'] and pk['bc'] != pj['bc']:
                        a, b = module_name(cf_a, entry_a), module_name(cf_b, entry_b)
                        partners.setdefault(a, set()).add(b)
                        partners.setdefault(b, set()).add(a)
    # each pair once: the modules with the most partners first
    printed = set()
    for a in sorted(partners, key=lambda m: (-len(partners[m]), m)):
        rest = sorted(b for b in partners[a] if frozenset((a, b)) not in printed)
        if rest:
            print(f"  {a}, with:")
            for b in rest:
                print(f"      {b}")
                printed.add(frozenset((a, b)))
    print(f"  {len(printed)} pairs." if printed else "  None.")

    print("\n4. Paths through other port types from a value received from a 1d vessel to a value sent to one.")
    paths = port_type_paths(analysed)
    for path in paths:
        print("  " + " -> ".join(f"{port_type} (from {module})" if port_type else f"used by {module}"
                                 for port_type, module in path))
    print(f"  {len(paths)} paths." if paths else "  None.")

    problems = [(cf, e, r) for cf, e, _, r in results if r['problems']]
    print("\n5. Not analysed, or analysed in part.")
    for config_file, entry in not_found:
        print(f"  {module_name(config_file, entry)}: component {entry.get('module_type')} not found in the "
              "*modules.cellml files")
    for config_file, entry, result in problems:
        for problem in result['problems']:
            print(f"  {module_name(config_file, entry)}: {problem}")
    for config_file, entry, _, result in results:
        for p in result['ports']:
            if p['bc'] in ('v', 'p') and not p['couplable'] and not p['multi_port']:
                print(f"  {module_name(config_file, entry)}: its vessel_port at the {p['label']} has fewer than two "
                      "variables")
    if not (not_found or problems):
        print("  None.")

    if args.all:
        print("\nPorts of every module with vessel_ports (sent value <- received values it depends on, with the "
              "coefficient; '*' = the sent value is a state).")
        for config_file, entry, module_file, result in results:
            print(f"  {module_name(config_file, entry)}, component in {_shown(module_file)}")
            if any(problem.startswith("algebraic loop inside") for problem in result['problems']):
                print("      algebraic loop inside the module: ports not analysed (section 5)")
                continue
            for i, p in enumerate(result['ports']):
                if not p['couplable']:
                    print(f"      {p['label']}: not couplable{' (multi_port)' if p['multi_port'] else ''}")
                    continue
                depends = result['depends'].get(i, {})
                state = '*' if p['sent'] in result['sent_states'] else ''
                text = ', '.join(f"{result['ports'][j]['received']} ({c})" for j, c in depends.items()) or 'none'
                print(f"      {p['label']} ({p['bc']}): receives {p['received']}, sends {p['sent']}{state} <- {text}")


if __name__ == '__main__':
    main()
