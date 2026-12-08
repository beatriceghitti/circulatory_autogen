/* Functions for index-name mapping of states and variables */
std::vector<std::string> moduleNames(const Model0d::VariableInfo states[], size_t nStates,
                                     const Model0d::VariableInfo variables[], size_t nVariables)
{
    /*
    Names of the modules of the model, from the components "<module>_module" of its states and variables (so also the
    modules without states), for generateHeaderKey().
    */
    const std::string mod_suffix = "_module";
    std::vector<std::string> modules;
    auto addModule = [&](const Model0d::VariableInfo& info) {
        std::string m = std::string(info.component);
        if (m.size() > mod_suffix.size() && m.compare(m.size() - mod_suffix.size(), mod_suffix.size(), mod_suffix) == 0) {
            m.erase(m.size() - mod_suffix.size());
            if (std::find(modules.begin(), modules.end(), m) == modules.end()) modules.push_back(m);
        }
    };
    for (size_t i = 0; i < nStates; ++i) addModule(states[i]);
    for (size_t i = 0; i < nVariables; ++i) addModule(variables[i]);
    return modules;
}

std::string generateHeaderKey(const Model0d::VariableInfo& info, const std::vector<std::string>& modules)
{
    /*
    Name "<module>/<name>" of a state or variable in the headers of the output files: used both to write them
    (openOutputFiles) and to read them (loadFromFile), so that the names always match.
    modules: the modules of the model (moduleNames()).
    */
    std::string mod_suffix = "_module";
    std::string mod_name = std::string(info.component);
    std::string var_name = std::string(info.name);

    // Variables of the "parameters" component (e.g. the values received from the 1d solver): CA names them
    // "<name>_<module>", so their module is the longest module name M such that the variable name ends with "_M". It is
    // not the first module whose name appears in it: v_in_leg_L_T is a variable of leg_L_T, not of leg_L, and
    // v_in_terminal_10 one of terminal_10, not of terminal_1. Without such a module: "parameters/<name>".
    if (mod_name == "parameters") {
        std::string detected_mod = "";
        for (const auto& m : modules) {
            const std::string var_suffix = "_" + m;
            if (m.size() > detected_mod.size() && var_name.size() > var_suffix.size()
                && var_name.compare(var_name.size() - var_suffix.size(), var_suffix.size(), var_suffix) == 0) {
                detected_mod = m;
            }
        }
        if (!detected_mod.empty()) {
            return detected_mod + "/" + var_name.substr(0, var_name.size() - detected_mod.size() - 1);
        }
        return "parameters/" + var_name;
    }

    // Handle standard modules (strip _module)
    size_t pos = mod_name.rfind(mod_suffix);
    if (pos != std::string::npos && pos == mod_name.size() - mod_suffix.size()) {
        mod_name.erase(pos);
    }
    
    return mod_name + "/" + var_name;
}

std::string extractNameFromHeader(std::string item) 
{
    /*
    Extract module and variable name from the file header, e.g., "1: heart/q_ra[m3];" -> "heart/q_ra"
    */

    // Remove the index prefix "1: "
    size_t colonPos = item.find(':');
    if (colonPos != std::string::npos) {
        item = item.substr(colonPos + 1);
    }
    // Remove the units "[m3]"
    size_t bracketPos = item.find('[');
    if (bracketPos != std::string::npos) {
        item = item.substr(0, bracketPos);
    }
    // Trim whitespace
    item.erase(0, item.find_first_not_of(" \t\r\n"));
    item.erase(item.find_last_not_of(" \t\r\n") + 1);
    return item;
}
/* End functions */

/* Functions for import/export of model outputs */
void Model0d::openOutputFiles(std::string outDir)
{
    int status;
	const char * aux;
	aux = outDir.c_str();
	status = mkdir(aux, S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    std::string mkdirError = (status != 0 && errno != EEXIST) ? strerror(errno) : ""; // an existing folder is fine

	std::string path = outDir+"sol0D_states.txt";
	outFileStates.open(path.c_str());
    path = outDir+"sol0D_variables.txt";
	outFileVars.open(path.c_str());
    if (!outFileStates.is_open() || !outFileVars.is_open()) {
        std::cerr << "0d solver :: ERROR: openOutputFiles() could not open the output files sol0D_states.txt and"
                  << " sol0D_variables.txt in " << outDir;
        if (!mkdirError.empty()) std::cerr << " (the folder could not be created: " << mkdirError << ")";
        std::cerr << std::endl;
        exit(1);
    }

    // column names "<module>/<name>[units]": the names are those that loadFromFile() reads (see generateHeaderKey())
    const std::vector<std::string> modules = moduleNames(STATE_INFO, STATE_COUNT, VARIABLE_INFO, VARIABLE_COUNT);
    std::string mod_suffix = "_module";
    int count = 0;
    outFileStates << "# 0: t[s]; ";
    for (size_t i = 0; i < STATE_COUNT; ++i) {
        idx_states_to_output.push_back(i);
        outFileStates << std::to_string(count+1) + ": " + generateHeaderKey(STATE_INFO[i], modules) + "["
                         + std::string(STATE_INFO[i].units) + "]; ";
        count++;
    }
    outFileStates << std::endl;
    outFileStates.flush();

    count = 0;
    outFileVars << "# 0: t[s]; ";
    for (size_t i = 0; i < VARIABLE_COUNT; ++i) {
    
        if (VARIABLE_INFO[i].type == EXTERNAL || VARIABLE_INFO[i].type == ALGEBRAIC){
            // the variables of the "parameters" component and of the modules (components "<module>_module")
            std::string component = std::string(VARIABLE_INFO[i].component);
            size_t pos = component.rfind(mod_suffix);
            if (component == "parameters" || (pos != std::string::npos && pos == component.size() - mod_suffix.size())) {
                outFileVars << std::to_string(count+1) + ": " + generateHeaderKey(VARIABLE_INFO[i], modules) + "["
                               + std::string(VARIABLE_INFO[i].units) + "]; ";
                idx_vars_to_output.push_back(i);
                count++;
            }
        }
    }
    outFileVars << std::endl;
    outFileVars.flush();
}

void Model0d::loadFromFile(const std::string& filename, double* targetArray, 
                            const Model0d::VariableInfo infoArray[], size_t infoSize,
                            bool useFirstRow) 
{
    // Initial values requested from a file (initStatePath, e.g. the output of a previous run): stop with an error if
    // they cannot be read, rather than silently starting from the default initial values.
    auto fail = [&](const std::string& message) {
        std::cerr << "0d solver :: ERROR: initial values from " << filename << ": " << message << std::endl;
        exit(1);
    };

    std::ifstream file(filename);
    if (!file.is_open()) fail("the file cannot be opened (check initStatePath, which must end with '/')");

    std::string headerLine;
    if (!std::getline(file, headerLine)) fail("the file is empty");

    // modules of the model, to name the variables of the "parameters" component as openOutputFiles() does
    const std::vector<std::string> modules = moduleNames(STATE_INFO, STATE_COUNT, VARIABLE_INFO, VARIABLE_COUNT);

    // Build Lookup Map
    std::map<std::string, int> lookup;
    for (size_t i = 0; i < infoSize; ++i) {
        lookup[generateHeaderKey(infoArray[i], modules)] = static_cast<int>(i);
    }

    // Parse Header Columns
    std::vector<int> colToArrayIndex;
    std::vector<std::string> unknownColumns;
    std::stringstream ss(headerLine);
    std::string item;
    while (std::getline(ss, item, ';')) {
        std::string cleaned = extractNameFromHeader(item);
        if (cleaned.empty()) continue; // after the last ';' of the header: not a column
        if (cleaned.find("t[s]") != std::string::npos || cleaned == "t" || cleaned == "0") {
            colToArrayIndex.push_back(-1); // "time" is not stored inside the statesLoc or varLoc arrays
        } else if (lookup.count(cleaned)) {
            colToArrayIndex.push_back(lookup[cleaned]); // match
        } else {
            colToArrayIndex.push_back(-2); // unknown: file header contains a variable name that doesn't exist in STATE_INFO or VARIABLE_INFO
            unknownColumns.push_back(cleaned);
        }
    }

    // Select the Data Row (only first or last row for now)
    std::string dataLine;
    if (useFirstRow) {
        while (std::getline(file, dataLine)) {
            if (!dataLine.empty()) break;
        }
    } else {
        std::string currentLine;
        while (std::getline(file, currentLine)) {
            if (!currentLine.empty()) dataLine = currentLine;
        }
    }
    if (dataLine.empty()) fail("the file has no data row");

    // Read all the values of the row: it must be complete, with numbers only (e.g. not the NaN of a failed run)
    std::vector<double> values;
    std::stringstream dataSS(dataLine);
    std::string token;
    while (dataSS >> token) {
        char* end = nullptr;
        double value = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
            fail("value " + token + " in column " + std::to_string(values.size()) + " of the "
                 + (useFirstRow ? "first" : "last") + " row is not a finite number");
        }
        values.push_back(value);
    }
    if (values.size() != colToArrayIndex.size()) {
        fail("the " + std::string(useFirstRow ? "first" : "last") + " row has " + std::to_string(values.size())
             + " values, but the header has " + std::to_string(colToArrayIndex.size()) + " columns");
    }

    std::vector<bool> loaded(infoSize, false);
    int loadedCount = 0;
    for (size_t colIdx = 0; colIdx < values.size(); ++colIdx) {
        int targetIdx = colToArrayIndex[colIdx];
        if (targetIdx >= 0) {
            targetArray[targetIdx] = values[colIdx];
            if (!loaded[targetIdx]) loadedCount++;
            loaded[targetIdx] = true;
        }
    }
    if (loadedCount == 0) fail("no column matches a state or variable of this model (file of another model?)");

    auto listNames = [](const std::vector<std::string>& names) {
        std::string list;
        for (size_t k = 0; k < names.size() && k < 5; ++k) list += (k ? ", " : "") + names[k];
        return names.size() > 5 ? list + ", ..." : list;
    };
    if (!unknownColumns.empty()) {
        std::cout << "0d solver :: WARNING: " << unknownColumns.size() << " columns of " << filename
                  << " are not in this model, and are ignored: " << listNames(unknownColumns) << std::endl;
    }
    if (infoArray == STATE_INFO && loadedCount < static_cast<int>(STATE_COUNT)) {
        std::vector<std::string> missing;
        for (size_t i = 0; i < STATE_COUNT; ++i) {
            if (!loaded[i]) missing.push_back(generateHeaderKey(STATE_INFO[i], modules));
        }
        std::cout << "0d solver :: WARNING: " << missing.size() << " states are not in " << filename
                  << ", and keep their default initial values: " << listNames(missing) << std::endl;
    }
    std::cout << "Successfully loaded " << loadedCount << " values from " << filename << std::endl;
}

void Model0d::writeOutput(double voiLoc)
{
    // Stop, before writing the row, if a value to write is not finite (inf or NaN): states first, so that a variable
    // reported here comes from its own equation, not from the solution.
    for (size_t i = 0; i < idx_states_to_output.size(); ++i) {
        const int k = idx_states_to_output[i];
        if (!std::isfinite(states[k])) {
            std::cerr << "0d solver :: ERROR: state " << STATE_INFO[k].component << "/" << STATE_INFO[k].name
                      << " is not finite at t = " << voiLoc << " s (" << states[k] << "): the " << solver_0d
                      << " solution has failed. Stopping before writing it to the output files." << std::endl;
            exit(1);
        }
    }
    for (size_t i = 0; i < idx_vars_to_output.size(); ++i) {
        const int k = idx_vars_to_output[i];
        if (!std::isfinite(variables[k])) {
            std::cerr << "0d solver :: ERROR: variable " << VARIABLE_INFO[k].component << "/" << VARIABLE_INFO[k].name
                      << " is not finite at t = " << voiLoc << " s (" << variables[k] << "), while all the states are: "
                      << "check its equation and the parameters it uses (e.g. a division by zero, or the square root or "
                      << "logarithm of a negative value). Stopping before writing it to the output files." << std::endl;
            exit(1);
        }
    }

    outFileStates << std::scientific << std::setprecision(18) << voiLoc << " ";
    for (size_t i = 0; i < idx_states_to_output.size(); ++i) {
		outFileStates << std::scientific << std::setprecision(18) << states[idx_states_to_output[i]] << " ";
    }
	outFileStates << std::endl;
    outFileStates.flush();

    outFileVars << std::scientific << std::setprecision(18) << voiLoc << " ";
    for (size_t i = 0; i < idx_vars_to_output.size(); ++i) {
		outFileVars << std::scientific << std::setprecision(18) << variables[idx_vars_to_output[i]] << " ";
    }
	outFileVars << std::endl;
    outFileVars.flush();
}

void Model0d::closeOutputFiles()
{
    outFileStates.close();
    outFileVars.close();
}
/* End functions */

/* Functions handling the MPI coupling with the 1d solver */
int Model0d::initCoupling(int couplerRank, double T0, double pre_time, double sim_time)
{
    // MPI has already been initialised and the world communicator split in main0d.cpp (setup_coupling()).
    // All messages go through the coupler: see coupler_mpi_common.h for the protocol.
    coupler_rank = couplerRank;

    DATA_LENGTH = COUPLING_DATA_LENGTH;
    zero_data_dt.assign(DATA_LENGTH, 0.0);
    parent_data_dt.assign(DATA_LENGTH, 0.0);
    zero_data.assign(N1d0d*DATA_LENGTH, 0.0);   // one row of DATA_LENGTH values per 1d-0d connection
    parent_data.assign(N1d0d*DATA_LENGTH, 0.0); // one row of DATA_LENGTH values per 1d-0d connection
    parent_data_vol.assign(N1d0dGlobal*DATA_LENGTH, 0.0); // one row of DATA_LENGTH values per global connection
    zero_data_flux.assign(N1d0d*DATA_LENGTH, 0.0); // one row {dM_k, M_k} per one-to-one connection (TAG_FLUX)
    accumulatorStart.assign(N1d0d, 0.0); // 1d-0d flux accumulators at the start of the global time step

    // Handshake: check that the coupler agrees on the coupling layout.
    // First check its length: a coupler built from another version of coupler_mpi_common.h would
    // otherwise stop the job with an MPI truncation error, or leave values of cfg uninitialised.
    MPI_Status status;
    MPI_Probe(coupler_rank, TAG_CONFIG, MPI_COMM_WORLD, &status);
    int n = -1;
    MPI_Get_count(&status, MPI_DOUBLE, &n);
    if (n != COUPLING_CONFIG_LENGTH) {
        std::cerr << "0d solver :: Error: the coupler sent " << n << " values in the handshake instead of "
                  << COUPLING_CONFIG_LENGTH << ": the coupler and this main0d were built from different versions"
                  << " of coupler_mpi_common.h (rebuild the coupler and regenerate the model)" << std::endl;
        return 1;
    }
    double cfg[COUPLING_CONFIG_LENGTH];
    MPI_Recv(cfg, COUPLING_CONFIG_LENGTH, MPI_DOUBLE, coupler_rank, TAG_CONFIG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // PETSc time integration scheme this main0d was built with (#define SOLVER_<scheme> above, set at generation)
#if defined(SOLVER_CN)
    const int petscScheme = PETSC_SCHEME_CN;
#elif defined(SOLVER_BDF1)
    const int petscScheme = PETSC_SCHEME_BDF1;
#elif defined(SOLVER_BDF2)
    const int petscScheme = PETSC_SCHEME_BDF2;
#else
    const int petscScheme = PETSC_SCHEME_NONE; // not built with the PETSc ODE solver
#endif
    
    const double mine[COUPLING_CONFIG_LENGTH] = {static_cast<double>(N1d0d), static_cast<double>(N1d0dGlobal), T0, pre_time, sim_time,
                                                tolTime, coupling_save_time(pre_time), coupling_end_time(pre_time, sim_time),
                                                static_cast<double>(petscScheme), static_cast<double>(N1d0dTot),
                                                static_cast<double>(COUPLING_PROTOCOL_VERSION)};
    // the message protocol must be the same in the coupler, in this main0d and in the 1d solver
    const int protocolCoupler = static_cast<int>(cfg[COUPLING_CONFIG_PROTOCOL_VERSION]);
    if (protocolCoupler != COUPLING_PROTOCOL_VERSION) {
        std::cerr << "0d solver :: ERROR: the coupler uses version " << protocolCoupler << " of the coupling protocol, "
                  << "this main0d version " << COUPLING_PROTOCOL_VERSION << ": rebuild the coupler (make -f MakefileCoupler "
                  << "in src/coupler) and regenerate the model from the same version of circulatory_autogen" << std::endl;
        return 1;
    }
    // the PETSc scheme must be the same in the coupler configuration file, in this main0d and in the 1d solver
    const int schemeCoupler = static_cast<int>(cfg[COUPLING_CONFIG_PETSC_SCHEME]);
    if (schemeCoupler != petscScheme) {
        std::cerr << "0d solver :: ERROR: PETSc scheme mismatch: the coupler configuration file uses "
                  << coupling_petsc_scheme_name(schemeCoupler) << ", but this main0d was built with "
                  << coupling_petsc_scheme_name(petscScheme) << ": regenerate the model, so that the coupler configuration"
                  << " file (ODEsolver, PETSc_solver), the 0d solver and the 1d solver (PETSc_solver in input.ini)"
                  << " use the same scheme (petsc_solver in solver_info of the user inputs)" << std::endl;
        return 1;
    }
    for (int j = 0; j < COUPLING_CONFIG_LENGTH; ++j) {
        if (j == COUPLING_CONFIG_PETSC_SCHEME) continue;
        if (std::abs(cfg[j]-mine[j]) > 1e-12*std::abs(mine[j])) {
            std::cerr << "0d solver :: Error: coupling mismatch with the coupler [N1d0d, number of global connections, T0, pre_time, sim_time, tolTime, tSave, tEnd, PETSc scheme, N1d0dTot, protocol version]: coupler {";
            for (int k = 0; k < COUPLING_CONFIG_LENGTH; ++k) std::cerr << (k ? ", " : "") << cfg[k];
            std::cerr << "} vs 0d solver {";
            for (int k = 0; k < COUPLING_CONFIG_LENGTH; ++k) std::cerr << (k ? ", " : "") << mine[k];
            std::cerr << "}" << std::endl;
            return 1;
        }
    }

    // 1d-0d connections of the coupler's connections file (written with the model): they must be the ones compiled into
    // this main0d (see COUPLING_CONN_FIELDS in coupler_mpi_common.h)
    const std::vector<std::map<std::string, int>> compiled = compiledConnections();
    const size_t nConn = static_cast<size_t>(N1d0dTot);
    std::vector<double> connCoupler(nConn*COUPLING_CONN_NFIELDS, 0.0);
    MPI_Probe(coupler_rank, TAG_CONN, MPI_COMM_WORLD, &status);
    MPI_Get_count(&status, MPI_DOUBLE, &n);
    if (n != static_cast<int>(connCoupler.size()) || compiled.size() != nConn) {
        std::cerr << "0d solver :: ERROR: the coupler sent " << n << " values for the 1d-0d connections instead of "
                  << connCoupler.size() << " (" << N1d0dTot << " connections x " << COUPLING_CONN_NFIELDS << " fields)" << std::endl;
        return 1;
    }
    MPI_Recv(connCoupler.data(), n, MPI_DOUBLE, coupler_rank, TAG_CONN, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    for (size_t i = 0; i < nConn; ++i) {
        const std::vector<double> row = coupling_connection_row(compiled[i]);
        for (int f = 0; f < COUPLING_CONN_NFIELDS; ++f) {
            const double valueCoupler = connCoupler[i*COUPLING_CONN_NFIELDS+f];
            if (valueCoupler != row[f]) {
                std::cerr << "0d solver :: ERROR: 1d-0d connection " << i+1 << ", " << COUPLING_CONN_FIELDS[f]
                          << ": the connections file read by the coupler (<networkName>_coupler1d0d.json, see its log) has "
                          << valueCoupler << ", but this main0d was built with " << row[f]
                          << " (-1: no such field): rebuild main0d (make), or regenerate the model" << std::endl;
                return 1;
            }
        }
    }
    std::cout << "0d solver :: 1d-0d connections checked with the coupler (" << N1d0dTot << ")" << std::endl;
    std::cout << "0d solver :: MPI coupling initialised, coupler is world rank " << coupler_rank << std::endl;

    return 0;
}

void Model0d::finaliseCoupling()
{
    // Tell the coupler that the 0d solver has completed its time loop.
    zero_data_dt[0] = voi;
    zero_data_dt[1] = 0.0;
    MPI_Send(zero_data_dt.data(), DATA_LENGTH, MPI_DOUBLE, coupler_rank, TAG_DONE, MPI_COMM_WORLD);

    std::cout << "### 0d solver :: MPI coupling finalised. ###" << std::endl;
}
/* End functions */