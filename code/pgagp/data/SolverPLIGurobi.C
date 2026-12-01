// Drop-in replacement for AGSol's SolverPLIGlpk (same class name / ABI) backed by the Gurobi C API.
// Semantics mirror SolverPLIGlpk.C: min sum x_j, x binary, every row covered >= 1; optional MIP start from initSol;
// stop as soon as an incumbent <= extLB (external lower bound) is found; _isOptimal = a feasible solution exists.
// Env knobs: AGSOL_GRB_THREADS (default 2), AGSOL_GRB_TIMELIMIT (seconds, default none), AGSOL_GRB_LOG (1 = verbose).
#include <iostream>
#include <string>
#include <cstdlib>
#include <vector>
extern "C" {
#include "gurobi_c.h"
}
using namespace std;

class SolverPLIGlpk {
    private:
        vector<double> _bestSolution;
        bool _isOptimal;
    public:
        int solveSCP (vector< vector<bool> > matrix, vector<int> initSol, double extLB);
        vector<double> getBestSolution() { return _bestSolution; };
        bool isOptimal() { return _isOptimal; }
};

static GRBenv *g_env = NULL;

int SolverPLIGlpk::solveSCP (vector< vector<bool> > matrix, vector<int> initSol, double extLB) {
    int nRows = matrix.size();
    int nCols = nRows ? matrix[0].size() : 0;
    _bestSolution.assign(nCols, 0.0); _isOptimal = false;
    if (nCols == 0) return 0;
    int err;
    if (!g_env) {
        err = GRBloadenv(&g_env, NULL);
        if (err) { cerr << "[SolverPLIGurobi] GRBloadenv failed: " << GRBgeterrormsg(g_env) << endl; exit(1); }
        const char *log = getenv("AGSOL_GRB_LOG");
        GRBsetintparam(g_env, "OutputFlag", (log && atoi(log)) ? 1 : 0);
        const char *thr = getenv("AGSOL_GRB_THREADS");
        GRBsetintparam(g_env, "Threads", thr ? atoi(thr) : 2);
        const char *tl = getenv("AGSOL_GRB_TIMELIMIT");
        if (tl) GRBsetdblparam(g_env, "TimeLimit", atof(tl));
    }
    GRBmodel *model = NULL;
    vector<double> obj(nCols, 1.0); vector<char> vt(nCols, GRB_BINARY);
    err = GRBnewmodel(g_env, &model, "SCP", nCols, obj.data(), NULL, NULL, vt.data(), NULL);
    if (err) { cerr << "[SolverPLIGurobi] GRBnewmodel: " << GRBgeterrormsg(g_env) << endl; exit(1); }
    GRBsetintattr(model, "ModelSense", GRB_MINIMIZE);
    // rows as sparse >= 1 constraints
    vector<int> ind; vector<double> val;
    for (int i = 0; i < nRows; i++) {
        ind.clear(); val.clear();
        for (int j = 0; j < nCols; j++) if (matrix[i][j]) { ind.push_back(j); val.push_back(1.0); }
        if (ind.empty()) continue;                                    // uncoverable row: GLPK would be infeasible; skip like a dead row
        err = GRBaddconstr(model, (int)ind.size(), ind.data(), val.data(), GRB_GREATER_EQUAL, 1.0, NULL);
        if (err) { cerr << "[SolverPLIGurobi] GRBaddconstr: " << GRBgeterrormsg(g_env) << endl; exit(1); }
    }
    // MIP start from the heuristic solution
    if (initSol.size()) {
        vector<double> start(nCols, 0.0);
        for (size_t k = 0; k < initSol.size(); k++) if (initSol[k] >= 0 && initSol[k] < nCols) start[initSol[k]] = 1.0;
        GRBsetdblattrarray(model, "Start", 0, nCols, start.data());
        cout << "[SolverPLIGurobi] Providing Gurobi with an initial viable solution (" << initSol.size() << " guards)" << endl;
    }
    // stop as soon as an incumbent matches the external lower bound (objective is integral)
    if (extLB > 0) GRBsetdblparam(GRBgetenv(model), "BestObjStop", extLB + 1e-6);
    err = GRBoptimize(model);
    if (err) { cerr << "[SolverPLIGurobi] GRBoptimize: " << GRBgeterrormsg(g_env) << endl; exit(1); }
    int status = 0, nsol = 0; GRBgetintattr(model, "Status", &status); GRBgetintattr(model, "SolCount", &nsol);
    if (nsol > 0) {
        double value = 0; GRBgetdblattr(model, "ObjVal", &value);
        GRBgetdblattrarray(model, "X", 0, nCols, _bestSolution.data());
        for (int j = 0; j < nCols; j++) _bestSolution[j] = (_bestSolution[j] > 0.5) ? 1.0 : 0.0;
        _isOptimal = true;
        cout << "[SolverPLIGurobi] Result: " << value << (status == GRB_OPTIMAL ? " (optimal)" : status == GRB_USER_OBJ_LIMIT ? " (reached external LB)" : " (status " + to_string(status) + ")") << endl;
    } else {
        cout << "[SolverPLIGurobi] No solution, status " << status << endl;
    }
    GRBfreemodel(model);
    return 0;
}
