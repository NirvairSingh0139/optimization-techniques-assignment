from fractions import Fraction as F
from collections import deque

# Find the cheapest feed blend using x kg of X and y kg of Y.
# X costs 3/kg and supplies 1 unit of nutrient A and 3 units of B per kg.
# Y costs 2/kg and supplies 2 units of A and 1 unit of B per kg.
# Supply at least 8 units of A and 9 of B within a weight limit of 7 kg.
# Minimize 3x + 2y with x + 2y >= 8, 3x + y >= 9, x + y <= 7, x,y >= 0.
# Subtract surplus e1,e2, add artificial a1,a2, and add weight slack s.

def solve_big_m():
    names = ["x", "y", "e1", "e2", "s", "a1", "a2"]
    rows = [list(map(F, row)) for row in [
        [1, 2, -1,  0, 0, 1, 0, 8],
        [3, 1,  0, -1, 0, 0, 1, 9],
        [1, 1,  0,  0, 1, 0, 0, 7],
    ]]
    basis = [5, 6, 4]
    # Maximize -3x - 2y - M(a1+a2). Each cost is (M coefficient, constant).
    cost = [(0, -3), (0, -2), (0, 0), (0, 0), (0, 0), (-1, 0), (-1, 0)]

    while True:
        reduced = [tuple(cost[j][k] - sum(cost[b][k] * rows[i][j]
                         for i, b in enumerate(basis)) for k in range(2))
                   for j in range(len(names))]
        enter = next((j for j, rc in enumerate(reduced) if rc > (0, 0)), None)
        if enter is None:
            break
        ratios = [(row[-1] / row[enter], basis[i], i)
                  for i, row in enumerate(rows) if row[enter] > 0]
        if not ratios:
            raise ValueError("Unbounded objective")
        step, _, leave = min(ratios)
        print(f"Enter {names[enter]}, leave {names[basis[leave]]}, step = {step}")
        pivot = [v / rows[leave][enter] for v in rows[leave]]
        for i, row in enumerate(rows):
            if i != leave:
                rows[i] = [a - row[enter] * b for a, b in zip(row, pivot)]
        rows[leave] = pivot
        basis[leave] = enter

    values = dict.fromkeys(names, F(0))
    for i, b in enumerate(basis):
        values[names[b]] = rows[i][-1]
    if values["a1"] or values["a2"]:
        raise ValueError("Infeasible original problem")
    print("Ingredient X =", values["x"], "kg")
    print("Ingredient Y =", values["y"], "kg")
    print("Minimum blend cost =", 3 * values["x"] + 2 * values["y"])


# Ship from three warehouses with supplies [7, 9, 18] to four destinations
# with demands [5, 8, 7, 14]. COST below gives per-unit route costs.
# Use Vogel penalties to construct an initial feasible shipment plan.
"""Vogel initial allocation for the balanced warehouse example."""
COST = [[19, 30, 50, 10], [70, 30, 40, 60], [40, 8, 70, 20]]
SUPPLY = [7, 9, 18]
DEMAND = [5, 8, 7, 14]


def total(plan):
    return sum(q * COST[i][j] for (i, j), q in plan.items())


def show(plan):
    for i in range(len(SUPPLY)):
        print(f"W{i + 1}:", [plan.get((i, j), 0) for j in range(len(DEMAND))])
    print("Total transportation cost =", total(plan))


def vogel(verbose=False):
    supply, demand = SUPPLY.copy(), DEMAND.copy()
    if sum(supply) != sum(demand):
        raise ValueError("This example requires balanced totals")
    plan = {}
    while any(supply):
        rows = [i for i, q in enumerate(supply) if q]
        cols = [j for j, q in enumerate(demand) if q]
        lines = [[(i, j) for j in cols] for i in rows]
        lines += [[(i, j) for i in rows] for j in cols]
        choices = []
        for line in lines:
            ranked = sorted((COST[i][j], i, j) for i, j in line)
            low, i, j = ranked[0]
            penalty = ranked[1][0] - low if len(ranked) > 1 else float("inf")
            choices.append((-penalty, low, i, j))
        _, _, i, j = min(choices)
        quantity = min(supply[i], demand[j])
        plan[i, j] = quantity
        supply[i] -= quantity
        demand[j] -= quantity
        if verbose:
            print(f"W{i+1} -> D{j+1}: {quantity} units")
    return plan



# Minimize the cost of the warehouse problem in vam.py while meeting every
# supply and demand. Start with Vogel's allocation, compute route reduced
# costs, and adjust shipments along alternating cycles until optimal.
"""Improve a Vogel plan using MODI potentials and alternating cycles."""



m, n = len(SUPPLY), len(DEMAND)


def tree_path(basis, start, end):
    # Warehouse nodes are 0..m-1. Destination nodes are m..m+n-1.
    graph = [[] for _ in range(m + n)]
    for i, j in basis:
        graph[i].append((m + j, (i, j)))
        graph[m + j].append((i, (i, j)))
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        for other, cell in graph[node]:
            if other not in seen:
                seen.add(other)
                queue.append((other, path + [cell]))
    return None


def improve(plan):
    plan = plan.copy()
    cells = [(i, j) for i in range(m) for j in range(n)]
    # Add zero basic cells if simultaneous exhaustion left a forest.
    for i, j in cells:
        if tree_path(plan, i, m + j) is None:
            plan[i, j] = 0
    while True:
        u, v = [None] * m, [None] * n
        u[0] = 0
        while None in u or None in v:
            for i, j in plan:
                if u[i] is not None:
                    v[j] = COST[i][j] - u[i]
                elif v[j] is not None:
                    u[i] = COST[i][j] - v[j]
        delta = {(i, j): COST[i][j] - u[i] - v[j]
                 for i, j in cells if (i, j) not in plan}
        print(f"Potentials: u = {u}, v = {v}")
        enter = next((cell for cell in delta if delta[cell] < 0), None)
        if enter is None:
            print("All reduced costs are nonnegative. The plan is optimal.")
            return plan
        i, j = enter
        path = tree_path(plan, i, m + j)
        theta, leave = min((plan[cell], cell) for cell in path[::2])
        print(f"Enter W{i+1}-D{j+1}: reduced cost = {delta[enter]}, quantity shifted = {theta}")
        plan[enter] = theta
        for k, cell in enumerate(path):
            plan[cell] += -theta if k % 2 == 0 else theta
        del plan[leave]



if __name__ == "__main__":
    print("PROBLEM 1 – BIG-M")
    solve_big_m()
    print("\nPROBLEM 2A – VAM INITIAL PLAN")
    initial_plan = vogel(verbose=True)
    show(initial_plan)
    print("\nPROBLEM 2B – MODI OPTIMAL PLAN")
    show(improve(initial_plan))
