import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy.optimize as sp

import time #to calculate time resolution when using scipy.optimize

## Name of most of the variables are in French but all comments, print, function's name and plots are in English
## Question 1 :

np.random.seed(1)
print("-------------- Question 1 --------------")
n = 20
m = 30
A = np.random.randn(m, n)
b = np.random.randn(m)

# variable definitions
x = cp.Variable(n)

# definition of Function, Objectives, and Constraints
objectif = 1/2 * (cp.norm(A @ x - b, 2))**2
contraintes = [x>=0,x<=1]

# Problem Definition and Resolution
probleme = cp.Problem(cp.Minimize(objectif),contraintes)
probleme.solve()

# display
print(f"Status : {probleme.status}")          # Returns whether or not there is an optimal value
print(f"Optimal value : {probleme.value}")  
print(f"x = {x.value}")

## Question 2

np.random.seed(1)
n = 0
m = 0
X = []
Y_Q2 = []
X_sol_Q2 = []

while (n<200):
    n += 20
    m += 30
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    # variable definitions
    x = cp.Variable(n)

    # definition of Function, Objectives, and Constraints
    objectif = 1/2 * (cp.norm(A @ x - b, 2))**2
    contraintes = [x>=0,x<=1]

    # Problem Definition and Resolution
    probleme = cp.Problem(cp.Minimize(objectif),contraintes)
    t0 = time.perf_counter()
    probleme.solve()
    temps_resolution_Q2 = time.perf_counter() - t0
    # temps_resolution_Q2 = float(probleme.solver_stats.solve_time)  For the sake of fairness, we will calculate the solution time using the `time` function for CVXPy and SciPy.

    Y_Q2.append(temps_resolution_Q2)
    X.append((n,m))
    X_sol_Q2.append(x.value)

plt.figure(figsize=(10, 5))
indices = range(len(X))
plt.plot(indices, Y_Q2, marker='o')
plt.xticks(indices, X, rotation=45)
plt.xlabel("(n, m)",fontsize=11)
plt.ylabel("Solution Time (s)")
plt.tight_layout()
#plt.title("Computation time for solving the constrained least-squares problem with CVXPY as a function of dimension $(n, m)$", fontsize=12)
plt.savefig('Q2.pdf', bbox_inches="tight")
plt.close()

## Question 3

print("-------------- Question 3 --------------")
np.random.seed(1) 
n = 0
m = 0
Y_Q3 = []
X_sol_Q3 = []

while(n<200):
    n += 20
    m += 30
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    # Definition of a function, objective function, and gradient
    def objectif(x):
        return 0.5 * np.sum((A @ x - b)**2)

    def gradient(x):
        return A.T @ (A @ x - b)

    # Definition of Constraints
    bornes = [(0, 1)] * n

    # Start's point
    x0 = np.zeros(n)

    # Rssolution with SLSQP
    t0 = time.perf_counter()
    res = sp.minimize(
        objectif,
        x0,
        method="SLSQP",
        jac=gradient,
        bounds=bornes,
        options={"ftol": 1e-9}  # Stop precision (1e-6 by default)
    )

    temps_resolution_Q3 = time.perf_counter() - t0
    Y_Q3.append(temps_resolution_Q3)
    X_sol_Q3.append(res.x)

plt.figure(figsize=(10, 5))
indices = range(len(X))
plt.plot(indices, Y_Q3, marker='o',color = "green",label = "Time SLSQP")
plt.plot(indices, Y_Q2, marker='o',color = "blue",label = "Time CVXPY")
plt.xticks(indices, X, rotation=45)
plt.xlabel("(n, m)",fontsize=11)
plt.ylabel("Solution Time (s)")
plt.legend(fontsize=10)
plt.tight_layout()
#plt.title("Computation time for solving the constrained least-squares problem using the SLSQP method as a function of dimension $(n, m)$",fontsize=12) 
plt.savefig('Q3_courbe_temps.pdf', bbox_inches="tight")
plt.close()

# Calculating the Difference in Resolution Time

Y = np.array(Y_Q2) - np.array(Y_Q3)
plt.figure(figsize=(10, 5))
indices = range(len(X))
plt.plot(indices, Y, marker='o')
plt.xticks(indices, X, rotation=45)
plt.xlabel("(n, m)",fontsize=11)
plt.ylabel("Time diff. ²²between CVXPY and Scipy.optimize ")
plt.tight_layout()
#plt.title("Difference in resolution time between CVXPY and the SLSQP method by dimension $(n, m)$",fontsize=12)
plt.savefig('Q3_courbe_difference_temps.pdf', bbox_inches="tight")
plt.close()

# Calculate the difference according to the euclidian norm for the solutions found
for i in range(len(X_sol_Q2)):
    diff_absolue = np.linalg.norm(X_sol_Q2[i] - X_sol_Q3[i])
    if diff_absolue > 1e-3:
        print(f"Difference between the two solutions regarding euclidian norm (n,m) = {20+20*i,30+30*i} : {diff_absolue}, gap too large, the solutions are different")
    else :
        print(f"Difference between the two solutions regarding euclidian norm  (n,m) = {20+20*i,30+30*i} : {diff_absolue}, same solution")

## Question 4

def solve_problem2(
        p_start=np.array([0, 0]), 
        p_goal=np.array([10, 8]),
        N=40,
        v_max=1,
        Q5 = False,
        filename = 'Q4_trajectoire.pdf',
        plot = True,
        affich_result = True):
    
    # variable definitions
    p = cp.Variable((N + 1, 2))

    # definition of Function, Objectives, and Constraints
    objectif = cp.Minimize(cp.sum_squares(p[1:] - p[:-1]))
    contraintes = [
        p[0] == p_start,
        p[N] == p_goal,
    ]
    if Q5 :
        contraintes.append(cp.norm(p[1:] - p[:-1], axis=1) <= v_max)

    # problem Definition and Resolution
    probleme = cp.Problem(objectif, contraintes)
    probleme.solve()

    # display
    if (probleme.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]):
        trajectoire = p.value
        x = trajectoire[:, 0]
        y = trajectoire[:, 1]
        if plot:
            plt.figure(figsize=(7, 5))
            plt.plot(x, y, marker='o', markersize=4, label="Optimal Trajectory")
            plt.scatter([p_start[0], p_goal[0]], [p_start[1], p_goal[1]], color='red', label="Start / Goal")
            plt.xlabel("$x$",fontsize=11)
            plt.ylabel("$y$",fontsize=11)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.axis('equal')
            plt.legend(fontsize=10)
            plt.tight_layout()
            if Q5 :
                #plt.title(f"Optimal drone trajectory in the plane $(x, y)$ subject to a maximum speed constraint v_max = {v_max}",fontsize=12)
                plt.savefig(f'Q5_trajectoire_vmax_{v_max}.pdf', bbox_inches="tight")
            else :
                #plt.title(f"Optimal drone trajectory in the plane $(x, y)$ without obstacles or speed limits ($N = {N}$)",fontsize=12)
                plt.savefig(filename, bbox_inches="tight")
            plt.close()
        if affich_result :
            label_vmax = ""
            if Q5 :
                label_vmax = f"v_max = {v_max} |"
            print(f"{label_vmax}Feasible ({probleme.status}) | Optimal objective = {probleme.value:.6f}")

        return trajectoire
    else :
        print(f"No optimal solution found for vmax = {v_max} ; statut CVXPY = {probleme.status}")
        return None

solve_problem2(affich_result = False)

## Question 5

print("-------------- Question 5 --------------")

for i in [0.2,0.3,0.4,0.6,0.8,1.0]:
    solve_problem2(v_max=i,Q5 = True,affich_result = True)

## Question 7
print("-------------- Question 7 --------------")

def solve_problem7(x0,
                   p_start=np.array([0, 0]), p_goal=np.array([10, 8]), 
                   N=40, 
                   v_max=1, 
                   obstacles=[(np.array([4.0, 3.5]), 1.5)], 
                   d=0.3,
                   plot = True,
                   affich_result = True,
                   filename = 'trajectoire_Q7.pdf'):
        
    # objective function and gradient definition
    def objectif(p):
        p = p.reshape((N + 1, 2))
        return np.sum((p[1:] - p[:-1])**2) 
        
    def gradient(p):
        p = p.reshape((N + 1, 2))
        grad = p*0
        grad[0] = 2*(p[0] - p[1])
        grad[N] = 2*(p[N] - p[N-1])
        for k in range(N-1):
            i = k+1
            grad[i] = 2 * (2*p[i] - p[i+1] - p[i-1])
        return grad.flatten()
        
    # definition of constraints
    def contrainte_egalite(p):
        p = p.reshape((N + 1, 2))
        return np.concatenate([p[0] - p_start, p[N] - p_goal])
        
    def contrainte_inegalite(p):
        p = p.reshape((N + 1, 2))
        distances = np.linalg.norm(p[1:] - p[:-1], axis=1)
        return v_max - distances

    def contrainte_obstacles(p):
        p = p.reshape((N + 1, 2))
        contraintes_obs = []
        for c, r in obstacles:
            distances_centre = np.linalg.norm(p[1:-1] - c, axis=1)
            contraintes_obs.append(distances_centre - (r + d))
        return np.concatenate(contraintes_obs)

    contraintes = [
        {'type': 'eq', 'fun': contrainte_egalite},
        {'type': 'ineq', 'fun': contrainte_inegalite},
        {'type': 'ineq', 'fun': contrainte_obstacles}
    ]

    # Start's point
    x0 = x0.flatten()

    # Resolution with SLSQP
    t0 = time.perf_counter()
    res = sp.minimize(
        objectif,
        x0,
        method="SLSQP",
        jac=gradient,
        constraints = contraintes,
        options={"ftol": 1e-9} 
        )    
    temps_resolution_Q7 = time.perf_counter() - t0


    # display
    trajectoire = res.x.reshape((N + 1, 2))

    # Complete verification of constraints
    err_bords = max(
        np.linalg.norm(trajectoire[0] - p_start),
        np.linalg.norm(trajectoire[N] - p_goal),
    )
    v_max_observee = np.max(np.linalg.norm(trajectoire[1:] - trajectoire[:-1], axis=1))
    violation_vitesse = max(0.0, v_max_observee - v_max)

    dists_min = []
    violations_obs = []
    for c, r in obstacles:
        d_min = np.min(np.linalg.norm(trajectoire[1:-1] - c, axis=1))
        dists_min.append(d_min)
        violations_obs.append(max(0.0, (r + d) - d_min))

    tol = 1e-6
    toutes_satisfaites = (
        res.success
        and err_bords <= tol
        and violation_vitesse <= tol
        and max(violations_obs) <= tol
    )
    max_violation = float(max([err_bords, violation_vitesse] + violations_obs))

    if res.success :
        if plot:
            x = trajectoire[:, 0]
            y = trajectoire[:, 1]
            plt.figure(figsize=(7, 5))
            plt.plot(x, y, marker='o', markersize=4, label="Optimal Trajectory")
            plt.scatter([p_start[0], p_goal[0]], [p_start[1], p_goal[1]], color='red', zorder=5, label="Start / Goal")

            for i, (c, r) in enumerate(obstacles):
                cercle_obs = plt.Circle(c, r, color='gray', alpha=0.5, label="Obstacle" if i == 0 else "")
                cercle_secu = plt.Circle(c, r + d, color='gray', fill=False, linestyle='--', label="Safety Zone" if i == 0 else "")
                plt.gca().add_patch(cercle_obs)
                plt.gca().add_patch(cercle_secu)

            plt.xlabel("$x$",fontsize=11)
            plt.ylabel("$y$",fontsize=11)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.axis('equal')
            plt.legend(fontsize=10)
            plt.tight_layout()
            #plt.title(f"Optimal drone trajectory obtained using the SLSQP method in the presence of {len(obstacles)} circular obstacle(s) (v_max = {v_max})",fontsize=12)
            plt.savefig(filename, bbox_inches="tight")
            plt.close()

        # Displaying the requested results
        if affich_result :
            print(f"------- Resolution for {len(obstacles)} obstacles")
            print(f"Success SLSQP            : {res.success} ({res.message})")
            print(f"Cost  : {res.fun:.6f}")
            print(f"Iterations     : {res.nit}")
            print(f"Computation time        : {temps_resolution_Q7:.4f} s")
            print(f"Maximum observed speed   : {v_max_observee:.6f} (limite <= {v_max})")
            for i, ((c, r), d_min) in enumerate(zip(obstacles, dists_min), start=1):
                print(f"Obstacle {i} min distance : {d_min:.6f} (required >= {r + d:.2f})")
            print(f"All constraints OK ? : {toutes_satisfaites} (tolerance = {tol})")
    else:
        if affich_result :
            print("No optimal solution found :", res.message)

    return {
    "trajectoire": trajectoire,
    "objectif": res.fun,
    "iterations": res.nit,
    "temps": temps_resolution_Q7,
    "max_violation": max_violation,
    "dists_min": dists_min,
    "satisfait": toutes_satisfaites,
    "converged" : res.success
    }

x0 = solve_problem2(plot=False,Q5 = True)

# Cases involving only 1 obstacle
obs_1 = [(np.array([4.0, 3.5]), 1.5)]
res_q7_1obs = solve_problem7(x0=x0 ,obstacles=obs_1 ,filename="Q7_trajectoire_1obs.pdf")

# Case involving 2 obstacles
obs_2 = [(np.array([4.0, 3.5]), 1.5),(np.array([7.0, 5.5]), 1.2)]
res_q7_2obs = solve_problem7(x0=x0 ,obstacles=obs_2 ,filename="Q7_trajectoire_2obs.pdf")

## Question 8
print("-------------- Question 8 --------------")

def solve_problem8(
        x0, 
        p_start=np.array([0.0, 0.0]), 
        p_goal=np.array([10.0, 8.0]), 
        N=40, 
        v_max=1.0, 
        obstacles=[(np.array([4.0, 3.5]), 1.5)], 
        d=0.3, 
        eps=1e-5, 
        max_iter=100, 
        plot = True, 
        iterations_plot = (0,1,2,4), 
        filename = 'Trajectoire_Q8.pdf',
        affich_result = True,
        delta=None):
    p_courant = x0.reshape((N + 1, 2))

    historique_trajectoires = [p_courant.copy()]
    historique_objectifs = [float(np.sum((p_courant[1:] - p_courant[:-1]) ** 2))]
    historique_changes = []
    converged = False

    # Plot's preparation
    if plot :
        plt.figure(figsize=(7, 5))
        plt.scatter(
            [p_start[0], p_goal[0]],
            [p_start[1], p_goal[1]],
            color="red",
            zorder=5,
            label="Start / Goal",
        )
        for i, (c, r) in enumerate(obstacles):
            cercle_obs = plt.Circle(
                c, r, color="gray", alpha=0.5, label="Obstacle" if i == 0 else ""
            )
            cercle_secu = plt.Circle(
                c,
                r + d,
                color="gray",
                fill=False,
                linestyle="--",
                label="Safety Zone" if i == 0 else "",
            )
            plt.gca().add_patch(cercle_obs)
            plt.gca().add_patch(cercle_secu)

    temps_resolution = 0.0
    historique_temps = []

    for j in range(max_iter):
        t = time.perf_counter()
        # Optimization variable for iteration j
        p = cp.Variable((N + 1, 2))

        # Quadratic Objective Function and Convex Constraints
        objectif = cp.Minimize(cp.sum_squares(p[1:] - p[:-1]))
        contraintes = [
            p[0] == p_start,
            p[N] == p_goal,
            cp.norm(p[1:] - p[:-1], axis=1) <= v_max,
        ]

        if delta is not None: #Question 9
            contraintes.append(cp.norm(p - p_courant, axis=1) <= delta)

        # Linearized obstacle constraints around p_courant (Equation 11)
        for c, r in obstacles:
            diff = p_courant[1:-1] - c
            dist = np.linalg.norm(diff, axis=1)

            # Safety if a point coincides with the center c
            zero_mask = dist < 1e-12
            if np.any(zero_mask):
                diff[zero_mask] = np.array([1e-6, 0.0])
                dist = np.linalg.norm(diff, axis=1)

            grad_phi = diff / dist[:, None]
            contraintes.append(
                dist + cp.sum(cp.multiply(grad_phi, p[1:-1] - p_courant[1:-1]), axis=1) >= r + d
            )

        # Solving the convex subproblem
        probleme = cp.Problem(objectif, contraintes)
        probleme.solve()

        if probleme.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or p.value is None:
            print(f"Stop at Iteration {j} : statut CVXPY = {probleme.status}")
            break

        p_next = p.value
        max_change = float(np.max(np.linalg.norm(p_next - p_courant, axis=1)))
        temps_resolution += time.perf_counter() - t #Stop the timer before the plot so that the plot isn't counted
        historique_temps.append(temps_resolution)

        # Display only for certain j's AND for the final trajectory
        est_finale = (max_change <= eps) or (j == max_iter - 1)
        if (plot and (j in iterations_plot or est_finale)):
            if est_finale :
                p_courant = p_next
            x = p_courant[:, 0]
            y = p_courant[:, 1]
            plt.plot(
                x, 
                y,
                color="green" if est_finale else None,
                linewidth=2 if est_finale else 1.5,
                marker="o", markersize=4 if est_finale else 3,
                label=f"Finale (j={j})" if est_finale else f"Iteration j={j}",
            )
            plt.xlabel("$x$",fontsize=11)
            plt.ylabel("$y$",fontsize=11)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.axis("equal")

        p_courant = p_next
        historique_trajectoires.append(p_courant.copy())
        historique_objectifs.append(float(probleme.value))
        historique_changes.append(max_change)

        # Stopping Criterion
        if max_change <= eps:
            converged = True
            break

    if plot :
        plt.legend(fontsize=10)
        plt.tight_layout()
        #plt.title(f"Evolution over successive iterations and final trajectory via sequential convex programming (SCP) with {len(obstacles)} obstacle(s)",fontsize=12)
        plt.savefig(filename, bbox_inches="tight")
        plt.close()

        # Graph of the objective as a function of iteration
        plt.figure(figsize=(7, 5))
        plt.plot(range(len(historique_objectifs)), historique_objectifs, marker="o", markersize=4)
        #plt.title("Objective Value as a Function of SCP Iterations", fontsize=12)
        plt.xlabel("SCP iteration $j$", fontsize=11)
        plt.ylabel("Objective value $J(p^j)$", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"Q8_objectif_iterations_{len(obstacles)}_obstacle_delta_{delta}.pdf", bbox_inches="tight")
        plt.close()

        # Graph of the maximum variation as a function of iteration
        plt.figure(figsize=(7, 5))
        iters = range(1, len(historique_changes) + 1)
        plt.plot(iters, historique_changes, marker="o", markersize=4, label=r"$\max_k \|p_k^{j+1} - p_k^j\|_2$")
        plt.axhline(eps, color="red", linestyle="--", label=r"Tolerance $\epsilon = 10^{-5}$")
        plt.yscale("log")
        #plt.title("Maximum trajectory change across SCP iterations", fontsize=12)
        plt.xlabel("SCP iteration $j$", fontsize=11)
        plt.ylabel(r"$\max_k \|p_k^{j+1} - p_k^j\|_2$", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(f"Q8_convergence_variation_{len(obstacles)}_obstacle_delta_{delta}.pdf", bbox_inches="tight")
        plt.close()
    # Complete verification of constraints on the final trajectory
    err_bords = max(
        np.linalg.norm(p_courant[0] - p_start),
        np.linalg.norm(p_courant[N] - p_goal),
    )
    v_max_obs = np.max(np.linalg.norm(p_courant[1:] - p_courant[:-1], axis=1))
    violation_vitesse = max(0.0, v_max_obs - v_max)

    dists_min = []
    violations_obs = []
    for c, r in obstacles:
        d_min = np.min(np.linalg.norm(p_courant[1:-1] - c, axis=1))
        dists_min.append(d_min)
        violations_obs.append(max(0.0, (r + d) - d_min))

    tol = 1e-6
    toutes_satisfaites = (
        converged
        and err_bords <= tol
        and violation_vitesse <= tol
        and max(violations_obs) <= tol
    )

    nb_iters = len(historique_changes)
    obj_final = historique_objectifs[-1]
    max_violation = float(max([err_bords, violation_vitesse] + violations_obs))

    if (delta is None and affich_result) :
        print(f"------- Verification ({len(obstacles)} obstacle(s))")
        print(f"Converged               : {converged} ({nb_iters} iterations, {temps_resolution:.4f} s)")
        print(f"Final objective         : {obj_final:.6f}")
        print(f"Boundary error          : {err_bords:.2e}")
        print(f"Max velocity observed   : {v_max_obs:.6f} (limit <= {v_max})")
        print(f"Resolution time         : {temps_resolution:.6f}")
        for i, ((c, r), d_min) in enumerate(zip(obstacles, dists_min), start=1):
            print(f"Obstacle {i} min distance : {d_min:.6f} (required >= {r + d:.2f})")
        print(f"All constraints OK ?    : {toutes_satisfaites} (tolerance = {tol})")
    return {
        "trajectoire": p_courant,
        "objectif": historique_objectifs[-1],
        "iterations": len(historique_changes),
        "temps": temps_resolution,
        "converged": converged,
        "dists_min": dists_min,
        "max_violation": max_violation,
        "historique_trajectoires": historique_trajectoires,
        "historique_objectifs": historique_objectifs,
        "historique_changes": historique_changes,
    }

# As question 7 we observe for 1 and 2 obstacles
x0 = solve_problem2(plot=False,Q5 = True)
# Cases involving only 1 obstacle
obs_1 = [(np.array([4.0, 3.5]), 1.5)]
res_q8_1obs = solve_problem8(x0=x0 ,obstacles=obs_1 ,filename="Q8_trajectoire_1obs.pdf")

# Cases involving 2 obstacles
obs_2 = [(np.array([4.0, 3.5]), 1.5),(np.array([7.0, 5.5]), 1.2)]
res_q8_2obs = solve_problem8(x0=x0 ,obstacles=obs_2 ,filename="Q8_trajectoire_2obs.pdf")

## Question 9
print("-------------- Question 9 --------------")

deltas = np.linspace(0, 1, 11)
x0 = res_q7_1obs["trajectoire"].copy()
x0[1:-1, 1] -= 1.0  # We shift y by -1 only at the interior points to obtain a solution that does not pass through the obstacle but is far from optimal
obs_1 = [(np.array([4.0, 3.5]), 1.5)]

for delta in deltas:
    res = solve_problem8(
        x0=x0,
        obstacles=obs_1,
        delta=delta,
        plot=False,
    )
    print(f"Delta = {delta} | Converged: {res['converged']} | Iterations: {res['iterations']} | Cost: {res['objectif']:.6f}")

##Question 10
print("-------------- Question 10 --------------")

N_q10 = 40
obstacles_q10 = obs_2 
s = np.linspace(0, 1, N_q10 + 1)

# Initial trajectories
x0_droite = solve_problem2(N=N_q10, plot=False, Q5=True, affich_result = False)

x0_haut = x0_droite.copy()
x0_haut[:, 1] += 3.0 * np.sin(np.pi * s)  # Detour above obstacles

x0_bas = x0_droite.copy()
x0_bas[:, 1] -= 3.0 * np.sin(np.pi * s)   # Detour below obstacles

np.random.seed(42)
x0_bruit = x0_droite.copy()
x0_bruit[1:-1] += np.random.randn(N_q10 - 1, 2) * 1.5  # Random perturbation

trajectoires_initiales = {
    "Straight line": x0_droite,
    "Upper detour": x0_haut,
    "Lower detour": x0_bas,
    "Noisy trajectory": x0_bruit,
}

resultats_q10 = []

for nom_init, x0_init in trajectoires_initiales.items():
    res_slsqp = solve_problem7(
        x0=x0_init.copy(),
        N=N_q10,
        obstacles=obstacles_q10,
        plot=False,
        affich_result = False
    )
    res_scp = solve_problem8(
        x0=x0_init.copy(),
        N=N_q10,
        obstacles=obstacles_q10,
        plot=False,
        affich_result = False
    )
    resultats_q10.append((nom_init, res_slsqp, res_scp))

print("-------------- Summary Question 10 ")
for nom_init, res_slsqp, res_scp in resultats_q10:
    print(f"------- Initial trajectory : {nom_init}")

    dists_slsqp = [round(float(d_min), 4) for d_min in res_slsqp["dists_min"]]
    print(
        f"SLSQP       | Converged: {res_slsqp['converged']} | Cost: {res_slsqp['objectif']:.6f} "
        f"| Iterations: {res_slsqp['iterations']} | Time: {res_slsqp['temps']:.4f} s "
        f"| Min obs dist: {dists_slsqp} | Max violation: {res_slsqp['max_violation']:.2e}"
    )

    dists_scp = [round(float(d_min), 4) for d_min in res_scp["dists_min"]]
    print(
        f"SCP + CVXPY | Converged: {res_scp['converged']} | Cost: {res_scp['objectif']:.6f} "
        f"| Iterations: {res_scp['iterations']} | Time: {res_scp['temps']:.4f} s "
        f"| Min obs dist: {dists_scp} | Max violation: {res_scp['max_violation']:.2e}"
    )
