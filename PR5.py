import tkinter as tk
from tkinter import ttk
import random
import matplotlib.pyplot as plt
from deap import base, creator, tools


# Генетичний алгоритм
def run_ga(pop_size, n_gen, cxpb, mutpb, indpb, elitism_size, ind_size):

    random.seed(42)

    if "FitnessMax" not in creator.__dict__:
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat,
                     creator.Individual, toolbox.attr_bool, ind_size)

    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda ind: (sum(ind),))
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=indpb)

    population = toolbox.population(n=pop_size)

    max_history = []
    avg_history = []

    for _ in range(n_gen):

        # оцінка
        fitnesses = list(map(toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        fits = [ind.fitness.values[0] for ind in population]
        max_history.append(max(fits))
        avg_history.append(sum(fits)/len(fits))

        # еліта
        elites = list(map(toolbox.clone, tools.selBest(population, elitism_size)))

        # відбір
        offspring = toolbox.select(population, len(population) - elitism_size)
        offspring = list(map(toolbox.clone, offspring))

        # зхрещування
        for i in range(1, len(offspring), 2):
            if random.random() < cxpb:
                toolbox.mate(offspring[i-1], offspring[i])
                del offspring[i-1].fitness.values
                del offspring[i].fitness.values

        # мутація
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        population = offspring + elites

    return max_history, avg_history


# ГРАФІК
def run():
    pop_size = int(entry_pop.get())
    n_gen = int(entry_gen.get())
    cxpb = float(entry_cx.get())
    mutpb = float(entry_mut.get())
    indpb = float(entry_indpb.get())
    elitism = int(entry_elite.get())
    ind_size = int(entry_size.get())

    max_hist, avg_hist = run_ga(pop_size, n_gen, cxpb, mutpb, indpb, elitism, ind_size)

    plt.figure(figsize=(8, 4))

    plt.plot(max_hist, label="Max Fitness")
    plt.plot(avg_hist, label="Avg Fitness")

    plt.xlabel("Покоління")
    plt.ylabel("Пристосованість")
    plt.title("Elitist GA")

    params_text = (
    f"Параметри:\n\n"
    f"Розмір популяції: {pop_size}\n"
    f"Кількість поколінь: {n_gen}\n"
    f"Зхрещування: {cxpb}\n"
    f"Мутації індивіда: {mutpb}\n"
    f"Мутації гена: {indpb}\n"
    f"Розмір еліти: {elitism}\n"
    f"Довжина індивіда: {ind_size}")

    plt.figtext(0.75, 0.5, params_text,
            fontsize=10,
            verticalalignment='center',
            bbox=dict(facecolor='white'))

    plt.legend()
    plt.tight_layout(rect=[0, 0, 0.75, 1])
    plt.show()


# ІНТЕРФЕЙС
root = tk.Tk()
root.title("Elitist GA")

frame = ttk.Frame(root, padding=10)
frame.grid()

labels = [
    "Розмір популяції",
    "Кількість поколінь",
    "Зхрещування",
    "Мутації індивіда",
    "Мутації гена",
    "Розмір еліти",
    "Довжина індивіда"]

defaults = ["100", "50", "0.9", "0.1", "0.02", "5", "50"]

entries = []

for i, (text, default) in enumerate(zip(labels, defaults)):
    ttk.Label(frame, text=text).grid(row=i, column=0)
    e = ttk.Entry(frame)
    e.insert(0, default)
    e.grid(row=i, column=1, pady=2)
    entries.append(e)

entry_pop, entry_gen, entry_cx, entry_mut, entry_indpb, entry_elite, entry_size = entries

ttk.Label(frame).grid(pady=8)
ttk.Button(frame, text="Старт", command=run).grid(row=7, column=0, columnspan=2)

root.mainloop()