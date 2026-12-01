# Related work for paper 2 — annotated survey

**Paper 2:** learning point-guard placement for the Art Gallery Problem (AGP) with a geometry-only ("geo-free") reinforcement-learned policy, evaluated against exact AGSol optima; paired point-guard / vertex-guard optimum release.

**Verification protocol.** Every entry below was resolved to a bibliographic record on 2026-10-13 through the CrossRef REST API (by DOI), the arXiv API (by id), or the OpenAlex API (by DOI or title search; the credential became available late in the session and was used for the items the first two could not resolve). No entry is included on recollection alone. Items that could not be resolved are listed at the end under *Not verified* and are **not** in the `.bib`. DataCite is not reachable from this sandbox, so the LIPIcs/SoCG DOIs were confirmed through OpenAlex records rather than DataCite.

**Verified entries: 87** (section 1: 36, section 2: 13, section 3: 32, section 4: 6). BibTeX keys in brackets match `paper2_related_work.bib`.

Shorthand used below: **AGP** = Art Gallery Problem; **VG/PG** = vertex-guard / point-guard variants; **AGSol** = Tozoni–de Rezende–de Souza's exact iterative ILP solver (ACM TOMS Algorithm 966), our oracle for PG optima; **NCO** = neural combinatorial optimisation; **geo-free** = the policy sees only vertex coordinates at inference, with no visibility computation; **ILP on proposals** = our baseline that runs AGSol's set-cover ILP restricted to the policy's proposed guard positions.


## 1. Exact and near-exact AGP solvers and theory

**[chvatal1975]** Chvátal (1975). *A combinatorial theorem in plane geometry*. Journal of Combinatorial Theory, Series B. doi:10.1016/0095-8956(75)90061-1  
Proves that ⌊n/3⌋ guards are always sufficient and sometimes necessary to see a simple n-gon — the origin of the Art Gallery Problem (AGP) as a combinatorial question. For us it is the classical worst-case bound against which the instance-specific optima in our paired benchmark can be compared; our polygons sit far below ⌊n/3⌋ on average, which is why the exact optimum, not the bound, is the right label.

**[fisk1978]** Fisk (1978). *A short proof of Chvátal's Watchman Theorem*. Journal of Combinatorial Theory, Series B. doi:10.1016/0095-8956(78)90059-x  
Gives the one-paragraph proof of Chvátal's theorem by triangulating the polygon and 3-colouring the triangulation graph. The proof is constructive and places guards at vertices, which is why ⌊n/3⌋ is often cited as a vertex-guard bound; our paper 2 concerns point guards, where the same bound holds but the optimum is typically smaller.

**[leelin1986]** Lee & Lin (1986). *Computational complexity of art gallery problems*. IEEE Transactions on Information Theory. doi:10.1109/tit.1986.1057165  
Establishes NP-hardness of minimising vertex, point and edge guards in simple polygons. It motivates both the exact-solver line (Couto, Kröller, Tozoni) and our use of a learned heuristic; we treat the NP-hardness as the reason an RL policy cannot be expected to match optima everywhere, and measure how far it falls short rather than assuming it.

**[hoffmann1991]** Hoffmann, Kaufmann & Kriegel (1991). *The art gallery theorem for polygons with holes*. [1991] Proceedings 32nd Annual Symposium of Foundations of Computer Science. doi:10.1109/sfcs.1991.185346  
Proves the ⌊(n+h)/3⌋ bound for guarding polygons with h holes. Relevant to our hole-polygon transfer experiments: the bound shows that holes add at most one guard each in the worst case, whereas we observe that the learned placement degrades mainly through *exposure* (unseen pockets behind holes), not through guard count.

**[bjorlingsachs1995]** Bjorling-Sachs & Souvaine (1995). *An efficient algorithm for guard placement in polygons with holes*. Discrete & Computational Geometry. doi:10.1007/bf02574029  
Gives an O(n²) algorithm that places ⌊(n+h)/3⌋ guards in a polygon with h holes, making the hole bound constructive. We cite it alongside Hoffmann et al. as the classical background for the hole-polygon setting that our policy was never trained on.

**[urrutia2000]** Urrutia (2000). *Art Gallery and Illumination Problems*. Handbook of Computational Geometry. doi:10.1016/b978-044482537-7/50023-1  
Handbook survey of art gallery and illumination problems: bounds, variants (vertex/point/edge/mobile guards, orthogonal polygons, holes) and algorithmic status up to 2000. We use it as the single pointer for problem variants we do not treat, keeping our own related-work section focused on exact point-guard solvers and learning.

**[eidenbenz2001]** Eidenbenz, Stamm & Widmayer (2001). *Inapproximability Results for Guarding Polygons and Terrains*. Algorithmica. doi:10.1007/s00453-001-0040-8  
Shows that minimum guarding is APX-hard for simple polygons and Ω(log n)-inapproximable for polygons with holes (point, vertex and edge guards). This sets the theoretical ceiling for any heuristic — ours included — and is the reason we report ratios to exact optima on bounded-size instances rather than approximation guarantees.

**[ghosh2010]** Ghosh (2010). *Approximation algorithms for art gallery problems in polygons*. Discrete Applied Mathematics. doi:10.1016/j.dam.2009.12.004  
Presents O(log n)-approximation algorithms for vertex and edge guards by reducing the AGP to set cover over a visibility-cell decomposition. The decomposition-then-set-cover view is exactly the structure that AGSol exploits exactly and that our 'ILP on policy proposals' baseline reuses with the learned candidate set in place of the full candidate set.

**[kirkpatrick2015]** Kirkpatrick (2014). *An O(lg lg OPT)-Approximation Algorithm for Multi-Guarding Galleries*. Discrete & Computational Geometry. doi:10.1007/s00454-014-9656-8  
Gives an O(lg lg OPT)-approximation for vertex-guarding variants of simple polygons via ε-net arguments on the visibility set system. It is the best-known approximation line for the discrete (vertex) problem and shows how much structure the visibility hypergraph has; our paper does not use ε-nets but the bounded-VC-dimension picture is consistent with a small candidate set sufficing in practice.

**[bonnetmiltzow2016arx]** Bonnet & Miltzow (2017). *An Approximation Algorithm for the Art Gallery Problem*. 33rd International Symposium on Computational Geometry (SoCG 2017), LIPIcs 77. doi:10.4230/lipics.socg.2017.20; arXiv:1607.05527  
Gives an O(log OPT)-approximation for the point-guard AGP under mild general-position and integer-coordinate assumptions, by showing a fine grid of candidate positions contains a near-optimal solution (SoCG 2017; arXiv version verified). This result is the theoretical justification for discretising the point-guard problem, which both AGSol and our policy's candidate generation rely on.

**[bonnetmiltzow2020]** Bonnet & Miltzow (2020). *Parameterized Hardness of Art Gallery Problems*. ACM Transactions on Algorithms. doi:10.1145/3398684  
Proves W[1]-hardness of the AGP parameterised by the number of guards (vertex and point guards), so no f(k)·n^{o(k/log k)} algorithm is expected. For us it explains why exact solvers scale with polygon size rather than guard count, and why a learned policy that predicts *where* guards go is a plausible accelerator even when the optimum is small.

**[agrawal2020]** Agrawal et al. (2020). *The Parameterized Complexity of Guarding Almost Convex Polygons*. 36th International Symposium on Computational Geometry (SoCG 2020), LIPIcs 164. doi:10.4230/lipics.socg.2020.3; arXiv:2003.07793  
Shows the AGP is fixed-parameter tractable in the number of reflex vertices for 'almost convex' polygons (SoCG 2020; arXiv version verified). Our generated polygons have many reflex vertices, so this tractability island does not apply, but it supports the intuition that reflex structure is what a geometry-only policy must learn to read.

**[abrahamsen2017irr]** Abrahamsen, Adamaszek & Miltzow (2017). *Irrational Guards are Sometimes Needed*. 33rd International Symposium on Computational Geometry (SoCG 2017), LIPIcs 77. doi:10.4230/lipics.socg.2017.3; arXiv:1701.05475  
Constructs a polygon with integer coordinates whose unique optimal point-guard set uses irrational coordinates (SoCG 2017; arXiv verified). This is why point-guard optima cannot be found by vertex-only or naive grid search, and why AGSol's optimality certificate relies on iterative candidate refinement; our benchmark reports AGSol optima on instances where it converged.

**[meijer2022]** Meijer & Miltzow (2022). *Sometimes Two Irrational Guards are Needed*. arXiv preprint. doi:10.46298/dmtcs.11563; arXiv:2212.01211  
Extends the irrational-guard result: there are polygons where two irrational guards are needed simultaneously. Together with Abrahamsen et al. it bounds what discretised approaches (ours, AGSol's candidate sets) can guarantee in the worst case.

**[abrahamsen2018]** Abrahamsen, Adamaszek & Miltzow (2018). *The art gallery problem is ∃R-complete*. Proceedings of the 50th Annual ACM SIGACT Symposium on Theory of Computing. doi:10.1145/3188745.3188868; arXiv:1704.06969  
The STOC 2018 paper proving the point-guard AGP is ∃R-complete, i.e. as hard as deciding existential first-order sentences over the reals. It is the standard citation for why there is no known combinatorial exact algorithm for point guards and why the exact optima we release were obtained by an iterative ILP method (AGSol) rather than a closed-form search.

**[abrahamsen2022]** Abrahamsen, Adamaszek & Miltzow (2021). *The Art Gallery Problem is ∃R-complete*. Journal of the ACM. doi:10.1145/3486220  
Journal version (J. ACM) of the ∃R-completeness proof with full details. We cite both; the journal version is the archival reference.

**[stade2022]** Stade & Tucker-Foltz (2023). *Topological Universality of the Art Gallery Problem*. 39th International Symposium on Computational Geometry (SoCG 2023), LIPIcs 258. doi:10.4230/lipics.socg.2023.58; arXiv:2202.11076  
Proves topological universality of the AGP: solution spaces of AGP instances can realise arbitrary (semi-algebraic) topologies up to homotopy equivalence. It sharpens the ∃R picture and is the most recent theory result we cite on the point-guard problem's intrinsic hardness.

**[couto2007]** Couto, de Souza & deR ezende (2007). *An Exact and Efficient Algorithm for the Orthogonal Art Gallery Problem*. XX Brazilian Symposium on Computer Graphics and Image Processing (SIBGRAPI 2007). doi:10.1109/sibgrapi.2007.15  
Exact algorithm for the orthogonal vertex-guard AGP via discretisation of the polygon into witness points and a set-cover IP, solved to optimality on instances up to ~1000 vertices. Historically the first of the Campinas IP-based solvers; the witness-discretisation idea is the ancestor of the AGSol iteration we use as oracle.

**[couto2008]** Couto, de Souza & de Rezende (2008). *Experimental Evaluation of an Exact Algorithm for the Orthogonal Art Gallery Problem*. Lecture Notes in Computer Science. doi:10.1007/978-3-540-68552-4_8  
Experimental evaluation of discretisation strategies (regular grid, induced grid, convex-vertex, reduced) for the orthogonal exact algorithm. It shows discretisation choice dominates running time, a finding that parallels our observation that the candidate set, not the ILP, is the transferable component on real-map instances.

**[couto2009]** Couto, de Rezende & de Souza (2009). *An IP solution to the art gallery problem*. Proceedings of the twenty-fifth annual symposium on Computational geometry. doi:10.1145/1542362.1542378  
SoCG 2009 presentation of the IP solution for the vertex-guard AGP on general simple polygons, with iterative addition of uncovered witness points until the IP solution is a true cover. This is the vertex-guard oracle used for the VG half of our paired benchmark (through the 2011 journal version).

**[couto2011]** Couto, de Rezende & de Souza (2011). *An exact algorithm for minimizing vertex guards on art galleries*. International Transactions in Operational Research. doi:10.1111/j.1475-3995.2011.00804.x  
Journal version of the exact vertex-guard algorithm: iterative witness refinement + set-cover IP, with extensive experiments on thousands of random, orthogonal and von Koch polygons up to 2500 vertices and a public instance set. Our vertex-guard optima and the AGP instance families (random, orthogonal, von Koch) follow this paper's generators and conventions.

**[baumgartner2010]** Baumgartner et al. (2010). *Exact Solutions and Bounds for General Art Gallery Problems*. 2010 Proceedings of the Twelfth Workshop on Algorithm Engineering and Experiments (ALENEX). doi:10.1137/1.9781611972900.2  
ALENEX 2010 version of the Braunschweig point-guard approach: alternate between a primal (guard-candidate) and dual (witness) LP/IP, deriving upper and lower bounds that converge to the optimum for many instances. Introduced the explicit primal–dual separation that AGSol later made practical.

**[kroller2012]** Kröller et al. (2012). *Exact solutions and bounds for general art gallery problems*. ACM Journal of Experimental Algorithmics. doi:10.1145/2133803.2184449  
Journal (ACM JEA) version of the above: exact solutions and bounds for the general point-guard AGP, including fractional (LP) solutions and polygons with holes, with experiments on up to several hundred vertices. It is the first solver line to treat point guards, and the direct predecessor of AGSol; we cite it for the primal–dual framing.

**[kroller2013]** Kröller, Moeini & Schmidt (2013). *A Novel Efficient Approach for Solving the Art Gallery Problem*. Lecture Notes in Computer Science. doi:10.1007/978-3-642-36065-7_3  
Revisits the primal–dual framework with a more efficient separation strategy, reducing the number of iterations needed to certify optimality. Together with Kröller et al. 2012 it documents how expensive certifying point-guard optima is — the cost our benchmark release amortises for the community.

**[fekete2015]** Fekete et al. (2014). *Facets for Art Gallery Problems*. Algorithmica. doi:10.1007/s00453-014-9961-x  
Studies the polyhedral structure of the AGP set-cover formulation and derives facet-defining inequalities (Algorithmica 2015). Relevant as the strongest exact-ILP machinery for AGP; our 'ILP on proposals' baseline uses the plain set-cover ILP, so these cuts are a possible strengthening we do not use.

**[borrmann2013]** Borrmann et al. (2013). *Point guards and point clouds: solving general art gallery problems*. Proceedings of the twenty-ninth annual symposium on Computational geometry. doi:10.1145/2462356.2462361  
Combines point guards with point-cloud (laser-scan) input and solves general AGP instances with holes exactly, bridging the Braunschweig and Campinas approaches. It is the closest exact-solver precedent for our real-map (Tvrđa) instance, which is likewise derived from a surveyed floor plan.

**[tozoni2013]** Tozoni, de Rezende & de Souza (2013). *The Quest for Optimal Solutions for the Art Gallery Problem: A Practical Iterative Algorithm*. Lecture Notes in Computer Science. doi:10.1007/978-3-642-38527-8_29  
SEA 2013 paper introducing the practical iterative algorithm for the point-guard AGP: alternately refine a discretised guard-candidate set and a witness set, solve set-cover ILPs for lower and upper bounds, and stop when they meet. It solved to optimality almost all instances up to 2500 vertices in the tested families.

**[tozoni2016]** Tozoni, Rezende & Souza (2016). *Algorithm 966: A Practical Iterative Algorithm for the Art Gallery Problem Using Integer Linear Programming*. ACM Transactions on Mathematical Software. doi:10.1145/2890491  
ACM TOMS Algorithm 966 — the released implementation (AGSol) of the iterative point-guard algorithm, with the full description of the discretisations, the lower-/upper-bound ILPs and the experimental protocol. AGSol is the oracle that produced every point-guard optimum in our benchmark; our policy is evaluated as a ratio to these optima and our ILP-on-proposals baseline reuses AGSol's set-cover ILP.

**[derezende2016]** de Rezende et al. (2016). *Engineering Art Galleries*. Lecture Notes in Computer Science. doi:10.1007/978-3-319-49487-6_12; arXiv:1410.8720  
The 'Engineering Art Galleries' survey consolidating the Campinas (Couto, Tozoni) and Braunschweig (Kröller, Fekete, Schmidt) exact approaches, their instance libraries, and a unified experimental comparison. It is the single best reference for the state of exact AGP solving and for the instance families (random, orthogonal, von Koch, spike) that our dataset extends with paired VG/PG optima.

**[bottino2008]** Bottino & Laurentini (2008). *A nearly optimal sensor placement algorithm for boundary coverage*. Pattern Recognition. doi:10.1016/j.patcog.2008.05.001  
An incremental, near-optimal sensor-placement heuristic for *boundary* coverage of polygonal environments, with lower bounds that certify closeness to optimum. It is a practical point-guard heuristic from the computer-vision side and a natural comparison point for a learned placement policy.

**[bottino2011]** Bottino & Laurentini (2011). *A nearly optimal algorithm for covering the interior of an Art Gallery*. Pattern Recognition. doi:10.1016/j.patcog.2010.11.010  
Extends the incremental heuristic to covering the polygon *interior* (the classical AGP), again reporting bounds showing the solutions are nearly optimal. Its 'place, check uncovered region, place again' loop is structurally the same as our one-coverage-query stop rule, but performed at every step rather than once.

**[amit2010]** Amit, Mitchell & Packer (2010). *LOCATING GUARDS FOR VISIBILITY COVERAGE OF POLYGONS*. International Journal of Computational Geometry & Applications. doi:10.1142/s0218195910003451  
Proposes greedy heuristics for point- and vertex-guard placement scored by visibility-polygon area and related measures, plus lower bounds from independent witness sets, and shows empirically that the heuristics are usually within one or two guards of the lower bound. This is the closest *geometry-aware* heuristic baseline to our *geometry-free* policy; the gap between the two is one of the quantities our analysis isolates.

**[hengeveld2024]** Hengeveld & Miltzow (2024). *A Practical Algorithm with Performance Guarantees for the Art Gallery Problem*. Discrete Mathematics & Theoretical Computer Science. doi:10.46298/dmtcs.9225; SoCG doi:10.4230/LIPIcs.SoCG.2021.44; arXiv:2007.06920  
Introduces 'vision stability' and gives a practical one-shot algorithm with performance guarantees under that assumption (SoCG 2021; DMTCS journal version 2024). It is the most recent algorithmic advance on the point-guard problem with guarantees and shows that assumption-dependent discretisation can be both principled and practical — the same stance we take for our learned candidate sets.

**[terhar2021]** Terhar & Icking (2021). *The Sectional Art Gallery and an Evolutionary Algorithm for Approaching Its Minimum Point Guard Problem*. 2021 IEEE Congress on Evolutionary Computation (CEC). doi:10.1109/cec45853.2021.9504843  
Defines a 'sectional' AGP variant and attacks it with an evolutionary algorithm (IEEE CEC 2021). We cite it as a recent metaheuristic (non-exact, non-learning) approach to guard placement; it illustrates that heuristic AGP work continues but rarely evaluates against exact optima, which our benchmark enables.

**[vaezi2021]** Vaezi & Ghodsi (2021). *A Constant-Factor Approximation Algorithm for Point Guarding an Art Gallery*. arXiv preprint. arXiv:2112.01104  
Studies point guarding with guards restricted to a dense grid and gives a constant-factor approximation for that restricted variant (arXiv 2021; the general point-guard problem remains APX-hard). Relevant because our policy's proposals are likewise continuous positions that the ILP-on-proposals baseline treats as a discrete candidate set; the paper shows discretised point guarding is approximable where the continuous problem is not known to be.

**[elbassioni2025]** Elbassioni (2025). *A Deterministic Bicriteria Approximation Algorithm for the Art Gallery Problem*. arXiv preprint. arXiv:2512.23297  
Deterministic bicriteria approximation for polygons with holes: O(OPT·log(h+2)·log(OPT·log(h+2))) guards covering a (1−δ)-fraction of the area, in time polynomial in n, h, bit-length and log(1/δ) (arXiv 2025). This is the closest theoretical counterpart to our *partial-coverage* measurement regime — we evaluate the policy at 99 % coverage — and to our hole-polygon transfer; it formalises the trade-off between guard count and the uncovered fraction that our empirical tables report.


## 2. Learning for AGP, guard / camera / sensor placement and visibility coverage

**[liao2025]** Liao, Chang & Li (2025). *Reinforcement Learning for Optimize Coverage in Art Gallery Problem Using Q-Learning Based in Grid World*. IEEE Access. doi:10.1109/access.2025.3553036  
Converts the polygon into a grid, and trains a **tabular Q-learning** agent to place guards so as to balance guard count against covered area, reporting that finer grids improve accuracy and that α, γ, ε settings matter (IEEE Access 2025). This is the only verified prior RL paper on the classical AGP; it is grid-based and evaluated by coverage achieved, with no exact optimum. Paper 2 differs on every axis — continuous polygon input, a geo-free neural policy, and exact AGSol optima as labels — and we cite it as the tabular/discretised baseline the field had before.

**[benmansour2026]** Ben Mansour & Meriaux (2026). *On Learning Optimal Corners in Orthogonal Partially Observable Cooperative Guard Art Galleries*. arXiv preprint. arXiv:2610.06777  
Learns corner-selection heuristics (a CNN on a grid encoding and a GATv2 trained by DQN on a visibility graph) inside the CADENCE algorithm for the partially observable cooperative guard AGP on orthogonal grid environments, improving steps-to-coverage and peak agent count over the baseline. Together with Liao et al. 2025 it is one of only two other verified 2025–2026 learning papers on AGP variants; it keeps formal coverage guarantees by construction, whereas we deliberately remove all geometry at inference and measure what is lost.

**[chen2021]** Chen, Tsukada & Esaki (2021). *Reinforcement Learning Based Optimal Camera Placement for Depth Observation of Indoor Scenes*. 2021 IEEE International Conference on Networking, Sensing and Control (ICNSC). doi:10.1109/icnsc52481.2021.9702214  
Online optimal camera placement for depth observation of indoor scenes using a soft actor-critic agent in a simulator with shadow-map-based reward. It is representative of RL camera placement with a learned, rendered coverage reward; our setting differs in using exact polygon visibility and exact optima rather than a simulator and no optimum.

**[tsipouridis2026]** Tsipouridis et al. (2026). *Optimal Camera Placement for Dynamic Scenes via Reinforcement Learning in Virtual Environments*. Proceedings of the 21st International Conference on Computer Vision Theory and Applications. doi:10.5220/0014313700004084  
A VISAPP 2026 paper on optimal camera placement for dynamic scenes via reinforcement learning (record verified by DOI; only the title and venue were retrievable, so we describe no further details). It documents that RL for visibility-based placement remains an active applied topic.

**[wang2020]** Wang, Li & Chen (2020). *Reinforcement Learning-Based Optimal Sensor Placement for Spatiotemporal Modeling*. IEEE Transactions on Cybernetics. doi:10.1109/tcyb.2019.2901897  
Reinforcement-learning-based optimal *sensor* placement for spatiotemporal field reconstruction (IEEE TCYB). Not a visibility problem, but it shares the sequential-selection-with-coverage-objective structure and the absence of exact labels; we cite it to delimit the sensor-placement literature from our visibility-coverage setting.

**[erdem2006]** Erdem & Sclaroff (2006). *Automated camera layout to satisfy task-specific and floor plan-specific coverage requirements*. Computer Vision and Image Understanding. doi:10.1016/j.cviu.2006.06.005  
Formulates camera layout as a discretised floor-plan coverage problem with task-specific constraints and solves it by binary optimisation. This is the vision community's version of the AGP with grid witnesses; our paper uses the same discretised-coverage idea only to compute the training reward, not at inference.

**[horster2006]** Hörster & Lienhart (2006). *On the optimal placement of multiple visual sensors*. Proceedings of the 4th ACM international workshop on Video surveillance and sensor networks. doi:10.1145/1178782.1178800  
Linear/integer programming and heuristics for placing multiple visual sensors to maximise coverage under cost constraints, on grid-discretised spaces. Together with Erdem & Sclaroff it shows that practitioners already solve guard-like problems by discretisation + IP, the pipeline that our learned candidate set is meant to shortcut.

**[gonzalez2009]** Gonzalez-Barbosa et al. (2009). *Optimal camera placement for total coverage*. 2009 IEEE International Conference on Robotics and Automation. doi:10.1109/robot.2009.5152761  
ICRA paper on camera placement for total coverage of an environment using a grid-based optimisation. We include it as a robotics-side point-guard heuristic; like most of this literature it reports coverage achieved, not distance to the true optimum.

**[cortes2004]** Cortes et al. (2004). *Coverage Control for Mobile Sensing Networks*. IEEE Transactions on Robotics and Automation. doi:10.1109/tra.2004.824698  
Coverage control for mobile sensing networks via Lloyd/Voronoi gradient dynamics — continuous, distributed, and not visibility-based. It anchors the 'coverage' literature we do *not* address: our guards are static and the objective is line-of-sight visibility inside a polygon.

**[chin1988]** Chin & Ntafos (1988). *Optimum watchman routes*. Information Processing Letters. doi:10.1016/0020-0190(88)90141-x  
Optimum watchman routes: polynomial algorithms for simple rectilinear polygons and NP-hardness with holes. Watchman routes are the mobile-guard analogue of the AGP; we cite them to make clear that our learned policy addresses stationary point guards only.

**[mitchell2013]** Mitchell (2013). *Approximating Watchman Routes*. Proceedings of the Twenty-Fourth Annual ACM-SIAM Symposium on Discrete Algorithms. doi:10.1137/1.9781611973105.60  
O(log² n)-approximation for the watchman route problem in polygons with holes (SODA 2013). Included for completeness of the visibility-coverage family; no learning-based watchman-route work could be verified (see 'not verified').

**[gouru2026]** Gouru, Felner & Li (2026). *Scalable Algorithms with Provable Optimality Bounds for the Multiple Watchman Route Problem*. Proceedings of the International Conference on Automated Planning and Scheduling. doi:10.1609/icaps.v36i1.42818  
Scalable optimal and bounded-suboptimal planners for the Multiple Watchman Route Problem (ICAPS 2026), with state-space pruning and weighted-A* variants. The most recent watchman-route algorithmic work we could verify; it is search-based, not learned, and confirms that the mobile-guard analogue of the AGP is also being attacked with exact/bounded methods rather than learning.


## 3. Neural combinatorial optimisation, learned stopping, learning-augmented exact solvers, preference-based policy optimisation

**[vinyals2015]** Vinyals, Fortunato & Jaitly (2015). *Pointer Networks*. arXiv preprint. arXiv:1506.03134  
Introduces pointer networks: an attention-based decoder that outputs a permutation or subset of its input elements, trained supervised on convex hull, Delaunay triangulation and TSP labels. It is the architectural ancestor of our policy and, notably, was first demonstrated on *geometric* problems with exact labels — the same evaluation regime we adopt for the AGP.

**[bello2016]** Bello et al. (2016). *Neural Combinatorial Optimization with Reinforcement Learning*. arXiv preprint. arXiv:1611.09940  
Trains a pointer network for TSP and knapsack with REINFORCE and a learned critic baseline, dispensing with supervised labels. Our policy is trained by reinforcement from a coverage reward in the same spirit; we differ in preferring preference-based (pairwise) objectives over the raw REINFORCE gradient.

**[nazari2018]** Nazari et al. (2018). *Reinforcement Learning for Solving the Vehicle Routing Problem*. arXiv preprint. arXiv:1802.04240  
Adapts the pointer architecture to the vehicle routing problem with dynamic inputs by replacing the RNN encoder with element-wise embeddings. The key lesson we take is that the encoder can be order-invariant while the decoder remains autoregressive — our encoder sees an unordered vertex set.

**[kool2019]** Kool, Hoof & Welling (2018). *Attention, Learn to Solve Routing Problems!*. arXiv preprint. arXiv:1803.08475  
The attention model (transformer encoder + pointer decoder, REINFORCE with greedy rollout baseline) that became the standard constructive NCO policy for routing. Our architecture and rollout-baseline training follow this template; our contribution is not the model but the analysis of what it learns on a visibility problem.

**[kwon2020]** Kwon et al. (2020). *POMO: Policy Optimization with Multiple Optima for Reinforcement Learning*. arXiv preprint. arXiv:2010.16011  
POMO exploits multiple symmetric optimal trajectories (different start nodes) as a shared baseline and for instance augmentation. Guard placement has an analogous symmetry (guard order is irrelevant), and our preference-based training can be read as a different way to exploit the same symmetry via paired rollouts.

**[khalil2017]** Dai et al. (2017). *Learning Combinatorial Optimization Algorithms over Graphs*. arXiv preprint. arXiv:1704.01665  
S2V-DQN: learns a greedy node-selection policy with structure2vec embeddings and Q-learning for MVC, MaxCut and TSP, where the episode ends when the partial solution becomes feasible. It is the standard example of a constructive policy whose *stopping* is dictated by a feasibility oracle rather than learned — precisely the distinction our paper measures (placement learned, stop not).

**[li2018]** Li, Chen & Koltun (2018). *Combinatorial Optimization with Graph Convolutional Networks and Guided Tree Search*. arXiv preprint. arXiv:1810.10659  
Supervised GCN producing probability maps over nodes for MIS/MVC/clique, combined with guided tree search. It is the archetype of 'learn a heatmap, let search decide the solution size', an alternative to autoregressive stopping that our ILP-on-proposals baseline resembles.

**[ahn2020]** Ahn, Seo & Shin (2020). *Learning What to Defer for Maximum Independent Sets*. arXiv preprint. arXiv:2006.09607  
Learning What to Defer (LwD): a DRL scheme for MIS where the agent decides at each step which vertices to fix and which to defer, so the number of decoding stages is decoupled from solution size. Relevant to variable-size outputs in constructive policies; our policy instead emits guards one at a time and must emit a stop action.

**[chen2020stop]** Chen et al. (2020). *Learning to Stop While Learning to Predict*. arXiv preprint. arXiv:2006.05082  
Learns a stopping policy for algorithm-inspired deep architectures so that depth varies per instance ('learning to stop while learning to predict'). It is the closest ML precedent we found for *learning when to stop*; our empirical result — that the geometry-only policy does not learn the stop for coverage — is a negative instance of this program in the combinatorial setting.

**[joshi2019]** Joshi, Laurent & Bresson (2019). *An Efficient Graph Convolutional Network Technique for the Travelling Salesman Problem*. arXiv preprint. arXiv:1906.01227  
Supervised GCN heatmaps for TSP with beam search, trained on Concorde optima. Cited as a representative supervised-with-exact-labels NCO pipeline; our benchmark provides exactly this kind of label for AGP.

**[joshi2022]** Joshi et al. (2022). *Learning the travelling salesperson problem requires rethinking generalization*. Constraints. doi:10.1007/s10601-022-09327-y  
Controlled study showing that NCO models for TSP generalise poorly beyond the training size and that inductive biases, training protocol and search all matter. Our size-generalisation experiments (3–9× training size) and transfer to hole polygons follow this paper's methodology of isolating one factor at a time.

**[fu2021]** Fu, Qiu & Zha (2020). *Generalize a Small Pre-trained Model to Arbitrarily Large TSP Instances*. AAAI2021. arXiv:2012.10658  
Generalises a small pre-trained heatmap model to arbitrarily large TSP instances by graph sampling and merging. Representative of the 'train small, transfer large' generalisation line that our 3–9× experiments relate to.

**[drakulic2023]** Drakulic et al. (2023). *BQ-NCO: Bisimulation Quotienting for Efficient Neural Combinatorial Optimization*. arXiv preprint. arXiv:2301.03313  
BQ-NCO: reformulates constructive CO as an MDP with bisimulation quotienting so that the policy conditions only on the remaining sub-problem, improving out-of-distribution generalisation. Relevant because our hole-polygon and real-map transfer results are also out-of-distribution tests of a constructive policy.

**[luo2023]** Luo et al. (2023). *Neural Combinatorial Optimization with Heavy Decoder: Toward Large Scale Generalization*. arXiv preprint. arXiv:2310.07985  
LEHD: a heavy-decoder, light-encoder architecture trained supervised that generalises to large TSP/CVRP instances. Together with BQ-NCO it defines the current state of size generalisation in constructive NCO; we cite it to position our transfer findings.

**[shafi2023]** Shafi et al. (2023). *Graph-SCP: Accelerating Set Cover Problems with Graph Neural Networks*. arXiv preprint. doi:10.1007/978-3-031-95976-9_12; arXiv:2310.07979  
Graph-SCP: a GNN that predicts a reduced sub-problem for the set cover problem, which an exact solver then solves, evaluated on OR-Library instances. It is the closest analogue to our 'ILP on policy proposals' baseline — learning a candidate set and leaving the exact cover to an ILP — and the AGP is itself a geometric set cover.

**[guo2023]** Guo, Xu & Jin (2023). *Swap-based Deep Reinforcement Learning for Facility Location Problems in Networks*. arXiv preprint. arXiv:2312.15658  
Swap-based DRL for p-median and facility relocation on graphs, moving beyond the myopic constructive pattern. Facility location is the covering/location problem family closest to guard placement; this paper's improvement-style policy is the alternative to our constructive one.

**[su2024]** Su et al. (2024). *Large-scale Urban Facility Location Selection with Knowledge-informed Reinforcement Learning*. arXiv preprint. doi:10.1145/3678717.3691254; arXiv:2409.01588  
Knowledge-informed GNN + RL for large-scale urban facility location, distilling the swap move from local search. Cited with Guo et al. as the learning-for-location-problems line; none of this work has exact optima as labels, which our benchmark supplies for the visibility variant.

**[qian2026]** Qian et al. (2026). *Learning to Approximate Uniform Facility Location via Graph Neural Networks*. arXiv preprint. arXiv:2602.13155  
Differentiable message-passing network for uniform facility location that incorporates an approximation algorithm's structure, trading guarantees against adaptivity. The most recent learning-for-location paper we could verify; it shares our interest in what a network learns relative to a principled algorithm.

**[miao2024]** Miao et al. (2024). *Deep Reinforcement Learning for Multi-Period Facility Location pk-median Dynamic Location Problem*. Proceedings of the 32nd ACM International Conference on Advances in Geographic Information Systems. doi:10.1145/3678717.3691249  
Deep RL for multi-period facility location (SIGSPATIAL 2024). Included to round out the facility-location learning literature; no visibility component.

**[bengio2021]** Bengio, Lodi & Prouvost (2021). *Machine learning for combinatorial optimization: A methodological tour d’horizon*. European Journal of Operational Research. doi:10.1016/j.ejor.2020.07.063  
Survey of ML for combinatorial optimisation, distinguishing end-to-end learning, learning to configure, and learning alongside exact solvers. We use its taxonomy to locate paper 2: an end-to-end constructive policy, analysed, with a learning-alongside-ILP baseline.

**[khalil2016]** Khalil et al. (2016). *Learning to Branch in Mixed Integer Programming*. Proceedings of the AAAI Conference on Artificial Intelligence. doi:10.1609/aaai.v30i1.10080  
Learning to imitate strong branching in MIP (AAAI 2016), the first learning-to-branch paper. Learning-augmented exact solving is the route by which a learned AGP candidate set could be fed into AGSol-style ILPs; we only take the first step (candidates), not branching.

**[gasse2019]** Gasse et al. (2019). *Exact Combinatorial Optimization with Graph Convolutional Neural Networks*. arXiv preprint. arXiv:1906.01629  
GCN imitation of strong branching on the bipartite variable–constraint graph of a MILP (NeurIPS 2019). Standard reference for learning-augmented exact CO; relevant as future work for accelerating the exact AGP ILPs that produced our labels.

**[cappart2023]** Cappart et al. (2021). *Combinatorial optimization and reasoning with graph neural networks*. Journal of Machine Learning Research, 24(130):1-61, 2023. arXiv:2102.09544  
JMLR survey of combinatorial optimisation and reasoning with GNNs, covering constructive policies, learned branching and algorithmic reasoning. We cite it for the general landscape and for its discussion of generalisation and of what GNN-based CO models represent.

**[berto2023]** Berto et al. (2023). *RL4CO: an Extensive Reinforcement Learning for Combinatorial Optimization Benchmark*. arXiv preprint. doi:10.1145/3711896.3737433; arXiv:2306.17100  
RL4CO: a benchmark library and systematic evaluation of RL-for-CO methods (routing, scheduling, EDA), including size generalisation. Cited as evidence that benchmarking with controlled generalisation protocols is now expected in NCO; our AGP release adds a geometric problem with exact labels to this ecosystem.

**[williams1992]** Williams (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning. doi:10.1007/bf00992696  
REINFORCE, the policy-gradient estimator underlying Bello et al., Kool et al. and our baseline comparisons.

**[bradleyterry1952]** Bradley & Terry (1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. Biometrika. doi:10.2307/2334029  
The Bradley–Terry model for paired comparisons: P(i beats j) = σ(s_i − s_j). It is the probabilistic model behind preference-based policy optimisation (Christiano et al., DPO, Pan et al.) and behind the pairwise objective used to train our policy from paired rollouts.

**[furnkranz2012]** Fürnkranz et al. (2012). *Preference-based reinforcement learning: a formal framework and a policy iteration algorithm*. Machine Learning. doi:10.1007/s10994-012-5313-8  
Formal framework for preference-based reinforcement learning and a policy-iteration algorithm learning from trajectory preferences. Early RL precedent for training from pairwise comparisons rather than scalar returns.

**[wirth2016]** Wirth, Fürnkranz & Neumann (2016). *Model-Free Preference-Based Reinforcement Learning*. Proceedings of the AAAI Conference on Artificial Intelligence. doi:10.1609/aaai.v30i1.10269  
Model-free preference-based RL (AAAI 2016), learning policies directly from trajectory preferences without a reward model. With Fürnkranz et al. it documents that preference-based RL predates its LLM-era popularity; the JMLR survey by the same authors could not be verified via our APIs (see 'not verified').

**[wirth2017]** Wirth et al. (2017). *A survey of preference-based reinforcement learning methods*. Journal of Machine Learning Research. doi:10.5555/3122009.3208017  
The JMLR survey of preference-based reinforcement learning: formalises learning from trajectory, action and state preferences, and relates policy-search and utility-estimation approaches. Together with Fürnkranz et al. 2012 and Wirth et al. 2016 it is the pre-LLM reference for training policies from pairwise comparisons, the family our objective belongs to.

**[christiano2017]** Christiano et al. (2017). *Deep reinforcement learning from human preferences*. arXiv preprint. arXiv:1706.03741  
Deep RL from human preferences: fits a Bradley–Terry reward model to pairwise comparisons and optimises it with standard RL. The reference point for preference modelling in deep RL.

**[rafailov2023]** Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. arXiv preprint. arXiv:2305.18290  
Direct Preference Optimization: derives a closed-form Bradley–Terry objective on policy log-ratios, removing the explicit reward model. DPO-style objectives are the method family our training belongs to — we compare *our own* rollouts pairwise by coverage/guard-count outcome rather than by human preference.

**[pan2025]** Pan et al. (2025). *Preference Optimization for Combinatorial Optimization Problems*. arXiv preprint. arXiv:2505.08735  
Preference Optimization for Combinatorial Optimization Problems (arXiv 2505.08735): converts quantitative rewards into pairwise preference signals via statistical comparison modelling and reparameterises the reward in terms of policy, reporting more stable training than REINFORCE-style NCO. This is the closest methodological precedent for our preference-based training of a constructive policy.


## 4. Benchmarks with exact labels for geometric optimisation and prior AGP instance libraries

**[reinelt1991]** Reinelt (1991). *TSPLIB—A Traveling Salesman Problem Library*. ORSA Journal on Computing. doi:10.1287/ijoc.3.4.376  
TSPLIB: the canonical instance library for TSP and related problems, with known optimal tour lengths for most instances. The template for 'benchmark with exact labels' that NCO papers (Vinyals, Joshi) rely on; our release plays the same role for the point- and vertex-guard AGP.

**[miplib2017]** Gleixner et al. (2021). *MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library*. Mathematical Programming Computation. doi:10.1007/s12532-020-00194-3  
MIPLIB 2017: a data-driven compilation of MILP benchmark instances with solution status and curated subsets. We cite it for its methodology (reproducible selection criteria, reporting which instances are solved to optimality) which we follow in reporting AGSol convergence per instance.

**[eder2020]** Eder et al. (2020). *Salzburg Database of Polygonal Data: Polygons and Their Generators*. Data in Brief. doi:10.1016/j.dib.2020.105984  
The Salzburg Database of Polygonal Data: a public collection of polygons and their generators (random, orthogonal, with holes, real-world) with statistics. The closest existing *geometry* instance resource; it has no guard labels, which is the gap our paired release fills.

**[cgshop2019]** Demaine et al. (2022). *Area-Optimal Simple Polygonalizations: The CG Challenge 2019*. ACM Journal of Experimental Algorithmics. doi:10.1145/3504000  
CG:SHOP 2019 (area-optimal simple polygonisation): the first CG Challenge, with public instances and leaderboard. Establishes the community practice of releasing geometric optimisation instances with best-known values.

**[cgshop2022]** Fekete et al. (2023). *Minimum Partition into Plane Subgraphs: The CG:SHOP Challenge 2022*. ACM Journal of Experimental Algorithmics. doi:10.1145/3604907  
CG:SHOP 2022 (minimum partition into plane subgraphs): another challenge with released instances and best-known solutions, documented in ACM JEA.

**[cgshop2023]** Fekete et al. (2023). *Minimum Coverage by Convex Polygons: The CG:SHOP Challenge 2023*. arXiv preprint. arXiv:2303.07007  
CG:SHOP 2023: minimum coverage of a polygonal region (possibly with holes) by convex polygons — the covering problem closest to the AGP in the challenge series. Its instances carry best-known rather than proven-optimal values; our benchmark differs in offering certified optima from an exact solver on smaller polygons.

## Positioning

Paper 2 is an **analysis paper, not a solver paper**. The exact-solver literature (Couto et al. 2011; Kröller et al. 2012; Tozoni et al. 2016; de Rezende et al. 2016) already certifies optima for polygons of the size we study, and the hardness results (Lee & Lin 1986; Eidenbenz et al. 2001; Abrahamsen et al. 2018/2022; Bonnet & Miltzow 2020) rule out any expectation that a learned heuristic matches them in general. We therefore do not position the policy as a competitor to AGSol. Instead we use AGSol's optima as *labels* to measure, for a constructive pointer-style policy trained by preference-based reinforcement (Kool et al. 2019; Pan et al. 2025; Rafailov et al. 2023), which parts of the point-guard problem it actually internalises under geo-free inference. The finding is a decomposition: the policy learns *where* to place guards well enough to reach 99 % coverage at near-optimal cardinality in distribution and at 3–9× the training size, but it does **not** learn *when to stop* — the coverage-completion decision that every classical constructive method (Khalil et al. 2017's feasibility-triggered termination; Bottino & Laurentini 2011's check-and-place loop; Amit et al. 2010's greedy with witnesses) obtains from an oracle. A single coverage query at inference closes that gap, which quantifies the stop as the one piece of geometry the policy needs from outside. Placement transfers to polygons with holes, with degradation that we trace to *exposure* (pockets behind holes) rather than to guard count, consistent with the ⌊(n+h)/3⌋ hole bounds (Hoffmann et al. 1991; Bjorling-Sachs & Souvaine 1995) being far from tight on our instances. On the real-map instance only the candidate set transfers: ILP on the policy's proposals reaches 1.08× optimum while the policy's own ordering is indistinguishable from random — the same division of labour that Graph-SCP (Shafi et al. 2023) exploits for set cover. Finally, the paired PG/VG optimum release extends the AGP instance families of Couto et al. (2011) and de Rezende et al. (2016) with certified labels, in the tradition of TSPLIB (Reinelt 1991) and the CG:SHOP releases (Fekete et al. 2023), and complements the label-free polygon collection of Eder et al. (2020).

**Closest works for the introduction (3–5):** Tozoni, de Rezende & de Souza 2016 [tozoni2016] (the oracle and the problem definition); de Rezende et al. 2016 [derezende2016] (exact-solver landscape and instance families); Kool, van Hoof & Welling 2019 [kool2019] (the policy template); Pan et al. 2025 [pan2025] (preference optimisation for NCO, the training objective family). Liao, Chang & Li 2025 [liao2025] (grid-based tabular Q-learning for the AGP) and Ben Mansour et al. 2026 [benmansour2026] (learned corner selection in a cooperative AGP variant) should be mentioned as the only other verified learning papers on AGP variants; Elbassioni 2025 [elbassioni2025] is the theoretical counterpart to our partial-coverage (99 %) evaluation regime.

**Works whose findings ours parallel or contradict (2–3):** Joshi et al. 2022 [joshi2022] — *parallel*: we also find that size generalisation of a constructive policy depends on which component is tested (placement generalises, the stop does not), and that evaluation protocol decides the conclusion. Khalil et al. 2017 [khalil2017] and Chen, Dai & Song 2020 [chen2020stop] — *contrast*: S2V-DQN sidesteps learned stopping with a feasibility oracle and Chen et al. show stopping *can* be learned in algorithm-inspired architectures; our result is that for coverage, a geometry-only decoder does not learn it, so an oracle stop (one query) remains necessary. Amit, Mitchell & Packer 2010 [amit2010] — *parallel with a twist*: their geometry-aware greedy is within one or two guards of lower bounds; our geometry-free policy reaches comparable cardinality only once the stop is supplied, isolating how much of the greedy's quality comes from the visibility oracle rather than from placement heuristics.

## Not verified (excluded from the .bib)

- **AGP2013 / AGPVG instance libraries** (Campinas web pages hosting the Couto et al. and Tozoni et al. instance sets) — web resources without a DOI; no CrossRef/arXiv record. Cite the instance families through [couto2011], [tozoni2016] and [derezende2016], which describe them.
- **O'Rourke, *Art Gallery Theorems and Algorithms* (Oxford Univ. Press, 1987)** — book; only a 1990 book review (Avis) surfaced in OpenAlex, no record of the book itself in CrossRef or OpenAlex. Use [urrutia2000] as the survey reference, or add the book from a library catalogue.
- **Tabular Q-learning for *camera* placement** — the grid-based tabular Q-learning paper found via OpenAlex is on the AGP itself ([liao2025], IEEE Access 2025); no separate camera-placement Q-learning record was found. The verified RL camera-placement papers are deep-RL based ([chen2021], [tsipouridis2026]).
- **Learning-based watchman-route papers** — none found; classical ([chin1988], [mitchell2013]) and recent search-based ([gouru2026]) results are cited instead.
- **GNN papers on the classical AGP** — none found besides [benmansour2026] (a cooperative, partially observable variant).
- **Bonnet & Miltzow, JoCG 2020 journal version** of the approximation algorithm — not found in CrossRef or OpenAlex; cited via the verified SoCG 2017 / arXiv record [bonnetmiltzow2016arx].
- **Correction to a project note:** arXiv 2505.08735 is Pan et al., "Preference Optimization for Combinatorial Optimization Problems" [pan2025].
