# Artificial Intelligence Assignment: Control of a Nuclear Reactor Under Uncertainty

**Artificial Intelligence**
Computer Science and Engineering Degree
Double Degree in Computer Science and Engineering and Business Administration
Degree in Artificial Intelligence

**Academic year 2025–2026**

---

## Contents

1. Statement
2. Tasks
   - 2.1 MDP modeling
   - 2.2 MDP generation by control iteration
   - 2.3 Control loop integration
   - 2.4 Implementation of evaluation metrics
   - 2.5 Experimentation and evaluation with different reactors
3. Provided code
4. Evaluation
   - 4.1 MDP modeling
   - 4.2 MDP generation by control iteration
   - 4.3 Control loop integration
   - 4.4 Implementation of evaluation metrics
   - 4.5 Experimentation
   - 4.6 Report
5. Rules
6. Use of generative AI

---

## 1 Statement

Nuclear energy is currently one of the most efficient and clean non-renewable energy sources available to humanity, and it is of great interest because of its ability to generate large amounts of electrical energy from a small quantity of nuclear fuel. In essence, its operation is similar to that of any conventional thermal power plant: heating water until high-pressure steam is generated to spin a turbine at high speed, which, through the phenomenon of electromagnetic induction, produces the desired electric current (see Figure 1). Nuclear power plants use nuclear reactors where, instead of burning fossil fuel, a controlled fission process of enriched material (Uranium-235 or U²³⁵, by means of uranium oxide pellets UO₂) takes place, releasing a large amount of heat. This heat warms a first water circuit (highly contaminated), which in turn heats a second circuit whose purpose is to move the turbine.

To control how much heat the reactor produces (and therefore how much energy is generated), a mechanism known as *control rods* is used. This is a set of rods usually made of boron, an element known for its neutron absorption capacity, which makes it possible to limit the number of neutrons that participate in the fission chain reaction, thus controlling the reactor temperature. Their operation can be understood as a kind of "barrier" that slows the reaction down, so that the more rods are inserted into the reactor core, the lower the reactivity and consequently the lower the energy produced (and vice versa).

In short, we know that the reactor power P = dW/dt will depend on the percentage of control rods inserted. Formalizing the previous knowledge in a simplified manner, we have the following relevant features in the design of a reactor core:

- **P**: Thermal power (W).
- **Σ_f**: Macroscopic fission cross-section (cm⁻¹).
- **φ**: Neutron flux (neutrons/(cm² · s)).
- **V**: Reactor core volume (cm³).
- **E_f**: Energy released per fission (J).

All these features are related through Equation 1, which allows us to determine the maximum power at which a given reactor can operate.

```
P_max = Σ_f · φ · V · E_f     (1)
```

Thanks to the ability to determine the theoretical maximum power of a reactor, we can model an equation that will allow us to know the power at which the reactor will operate as a function of the percentage of control rods inserted into the core (Equation 2):

```
P(B) = P_max · e^(-kB)  |  k = -ln(10⁻⁶ / P_max)     (2)
```

Where B is the percentage of control rods inserted, with B ∈ [0, 1], and where k is a constant that takes its corresponding value depending on P_max. To better understand this dynamic model, let us substitute the value 100% (that is, 1) for B, simulating that all control rods have been inserted. The result is:

```
P(B=1) = P_max · e^(-k·1) = P_max · e^(-k) = P_max · e^(ln(10⁻⁶/P_max)) = 10⁻⁶ ≈ 0
```

That is, if all control rods are inserted, the resulting power value is very close to zero. On the other hand, let us see what happens when we substitute B = 0:

```
P(B=0) = P_max · e^(-k·0) = P_max · e⁰ = P_max · 1 = P_max
```

As expected, the reactor operates at maximum power when no control rods are inserted, matching the behavior expected from the dynamic model.

Up to this point everything seems correct and apparently we have an analytical (exact) dynamic model that allows us to control perfectly the power at which our reactor operates. The reality is that the nuclear fission process is incredibly more complex and involves a series of details and characteristics that are impossible to control, predict, or directly measure accurately, which means that reactor operation has a considerable degree of uncertainty that makes reactors especially difficult to control, something critical given the risk associated with possible nuclear accidents.

In reality, in reactors, when trying to raise or lower the power at which they operate, this action does not always respond deterministically. For example, we may want to reduce the operating power by one unit on the production scale and, due to a temporary xenon poisoning effect (very common in reactors), the power drops by two units instead of one. In order to carry out control under this degree of uncertainty, reactors are systematically studied so as to determine the probabilities associated with the different actions that can be performed.

In the problem proposed in this assignment, a Spanish nuclear power plant has decided to rely on MDPs (*Markov Decision Processes*) as the central technique for managing the control of nuclear reactors under uncertainty. The fundamental idea is that a nuclear reactor has its power stratified into 100 discrete levels (percentages of power at which the reactor operates), ranging from 0 to 99. In this way, the first level would be 0%–1%, the second would be 1%–2%, and so on until reaching 99%–100%. Any real power level is automatically discretized into these intervals; for example, a power of 33.88% would be discretized into level 33, which covers from 33% to 34% power. For a better understanding of this concept, see Figure 2.

On the other hand, the only three operations that can be performed in the task of controlling a reactor are:

1. **Decrease**: Referred to as the *decrease* action (d), its goal is to reduce the reactor power by one level. With some probability, the power will sometimes not be reduced, and in other cases it will be excessively reduced by two levels.

2. **Maintain**: Referred to as the *maintain* action (m), its goal is to keep the reactor power at a specific level. With some probability, the power will sometimes remain at the desired level, but other times it will increase by one level or decrease by one.

3. **Increase**: Referred to as the *increase* action (i), its goal is to increase the reactor power by one level. With some probability, the power will sometimes not be increased, and in other cases it will be excessively increased by two levels.

Summarizing the possible outcomes of actions in the reactor, we have:

**Table 1:** Possible outcomes associated with the *decrease* action (d).

| Action | -2 | -1 | 0 |
|--------|----|----|---|
| d | Undesired | Desired | Undesired |

**Table 2:** Possible outcomes associated with the *maintain* action (m).

| Action | -1 | 0 | +1 |
|--------|----|---|----|
| m | Undesired | Desired | Undesired |

**Table 3:** Possible outcomes associated with the *increase* action (i).

| Action | 0 | +1 | +2 |
|--------|---|----|----|
| i | Undesired | Desired | Undesired |

In conclusion, the dynamic model will allow us to know at what power our reactor will operate as a function of the percentage of control rods inserted, but the uncertainty in the three possible control actions will have to be handled through an MDP that allows learning, for each state, the optimal policy (best action) that must be carried out. The following sections detail the technical aspects related to the work expected from the student.

---

## 2 Tasks

To achieve the proposed objectives, the assignment is broken down into the following sequence of tasks, which must be completed as separate but related exercises.

### 2.1 MDP modeling

For this section, you are asked to:

1. Mathematically model the *Markov Decision Process* (MDP), using the fundamental definition studied in class. It is very important to provide all the necessary detail that makes it possible to define the states, actions, transitions, and costs of the MDP.

2. Calculate how many states and actions there are in the MDP, as well as the number of dimensions of the transition matrix **P** and the cost matrix **C**.

3. Create a graph-based visual representation describing the topology (network) of the MDP.

### 2.2 MDP generation by control iteration

The way in which the control system is expected to use an MDP is as follows:

- The plant receives an energy demand curve (the power at which the grid needs the reactor to operate from 0% to 100%), composed of a sequence of demand points.
- Let us select the current demand point and calculate the difference between that demand and the power supplied by each of the levels (choosing the lower bound of each interval).
- For example, if the demand d_t = 0.33, the difference with level 10 would be Δ_t^(10) = 0.33 − 0.1 = 0.23. For level 50, the difference would be Δ_t^(50) = 0.33 − 0.5 = −0.17.
- If the absolute value of these differences is computed, the distances between the current demand and the different levels are obtained, and these distances serve as the costs used by the MDP.
- As an additional requirement, the distances (costs) associated with actions that move away from the target must be multiplied by ×2. To understand this, let us look at the following example: the current demand is d_t = 0.33 and I want to calculate the cost C(s, a, s') associated with transitioning from power level 50 to 51 through the *increase* action. The original distance would be |Δ_t^(51)| = |0.33 − 0.51| = 0.18, so the destination level 51 (whose power is 0.51) was above 0.33, and taking the *increase* action implies actively moving away from the target power established by the current demand. Therefore, C(s, a, s') = 2 · |Δ_t^(51)| = 0.36. The same happens for the *decrease* action, where decreasing the power level when the demand is above should also be penalized.
- This process implies recalculating the cost matrix **C** and must be repeated iteratively for each control iteration, which is equivalent to repeating it for each point on the demand curve, adjusting the MDP costs so that distances associated with transitions that contradict the goal of reaching the current demand level are penalized (see Figure 3).

To complete this section, you are asked to:

1. Implement a function capable of generating the probability (transition) matrix **P** from the probabilities associated with the actions defined for a specific reactor. For each reactor there will be 3 probability tables available (following the scheme of the tables from the previous section) establishing the transition casuistry linked to each of the actions. It is important to take into account that the transition probabilities must be the same for any state and that it must never be possible to achieve a power lower than 0% or higher than 100%. Note: the matrix **P** should only be calculated once, since it remains constant throughout the different iterations.

2. Implement a function capable of generating the cost matrix **C** of the MDP. This matrix must be calculated following the previous specifications, taking into account that one matrix must be generated per iteration (therefore there will be one MDP per iteration) and that actions contradictory to the objective of convergence toward the current demand value must be penalized.

3. Integrate the generation of matrix **P** and matrix **C** into a single function that solves one control iteration; that is, a function that resolves which action (d, m, or i) must be taken given a current demand level d_t. This function will be the one that builds the MDP from both matrices and solves it by means of the *Value Iteration* algorithm in order to determine the optimal policy to be executed in each state. Based on the power level prior to instant t for which the demand is being calculated, it will be determined in which state of the MDP the system is, so that the function returns exclusively the optimal action for that state. To do this, students must use the Python library `pymdptoolbox`, which implements the definition of MDPs and their solution through different algorithms, including *Value Iteration*. In order to master the use of the library, students are referred to the official documentation.

### 2.3 Control loop integration

Once the function that executes one control iteration has been implemented (last point of the previous section), the system already has the response of the control system for a given demand level. However, this must be replicated for each point in the demand curve that serves as input to the system. The execution of the control iterations throughout the entire energy demand curve will be referred to as the control loop.

To complete this section, you are asked to:

1. Implement the function that performs the control loop for all the points received in the demand curve. The function will call the previously implemented method that solves one control iteration and returns the action to be performed in the current state. The idea is that the system must imitate the stochastic character of the reactor, so if the control iteration determined that action m must be executed at instant t, the state to which it transitions (−1, 0, or +1) must be randomly chosen precisely according to the transition probabilities defined for the reactor. To ensure that the system responses transition probabilistically toward the corresponding states, it is recommended to use the Python library Numpy (specifically the module `numpy.random`).

2. The output of the function implementing the control loop must be the history of the reactor response to the demand; that is, a time series (it is advisable to store it in a Numpy Array) containing the different power levels (between 0 and 1) with which the reactor has responded to the demand over time.

### 2.4 Implementation of evaluation metrics

Once the reactor control system has been completed, students are additionally asked to implement four metrics that assess the quality of a regression, since our problem consists of making the reactor response curve resemble the power demand curve as closely as possible. To this end, the four metrics to implement are:

1. **Mean Absolute Error**: Computes the average of the sum of the absolute errors (differences between the "real" value = demand and the "predicted" value = response). Its formula is:

   ```
   MAE(y, ŷ) = (1/N) Σ |y_i - ŷ_i|
   ```

2. **Mean Squared Error**: Computes the average of the sum of the squared errors (differences between the "real" value = demand and the "predicted" value = response). Its formula is:

   ```
   MSE(y, ŷ) = (1/N) Σ (y_i - ŷ_i)²
   ```

3. **R² Coefficient**: Measures the quality of the regression by comparing it with what a mean-based estimator would do. The closer its value is to 1, the better the regressor. If, on the other hand, values ≤ 0 are obtained, the coefficient indicates that the regressor is equally effective as, or even worse than, a mean. Its formula is:

   ```
   R²(y, ŷ) = 1 - [Σ(y_i - ŷ_i)²] / [Σ(y_i - ȳ)²]
   ```

4. **Pearson Correlation Coefficient**: Measures the degree of relationship (positive or negative) between two variables. It returns values bounded by the interval [−1, 1]. If the regression is perfect, the Pearson correlation is equal to 1. The fundamental limitation is that it always assumes linear correlations. Its formula is:

   ```
   Corr(y, ŷ) = Cov(y, ŷ) / (σ(y) · σ(ŷ))
   ```

These regression evaluation metrics will be used to quantify and compare how well the different reactors and their corresponding MDP-based control systems respond to demand curves. For the implementation, using Numpy is recommended, although the use of libraries that facilitate these metrics such as `scikit-learn` or `Scipy` is allowed. The concepts of regression and its corresponding metrics are not the main focus of this assignment, although they are very useful and will become meaningful in future subjects such as *Machine Learning*, *Artificial Neural Networks*, and *Data Analysis*.

### 2.5 Experimentation and evaluation with different reactors

A set of nuclear reactors defined in JSON files with different physical characteristics and varied probability distributions is provided. The idea is that students should test, as a necessary but not sufficient requirement, all the reactors they are given and, once they have obtained the corresponding results (from the plots generated by the system and the regression quality metrics previously implemented), they should be able to add new fictitious reactors with different physical characteristics, but above all, with different probability distributions, allowing them to test extreme cases, ideal reactors, dangerous reactors, etc.

It is important to understand that generating reactors with random probability distributions simply increases the experimental volume, but this does not add value to a system that has already been validated as functional on the basis of the reactors provided in the statement. Therefore, it is advisable for students to design new probability distributions that, as mentioned previously, allow exploration of the limits of the control system and produce results that are worth discussing later in the report. There is no minimum or maximum number of experiments that must be carried out, but it is advisable that experimentation be varied enough to test all possible "types" of scenarios.

---

## 3 Provided code

Base code written in Python (the language in which the system implementation will be developed) is provided, and students must work from it to implement the MDP-based control system. The student's objective is to complete the code of certain unimplemented functions that are key to the system. These functions will not be programmed, although they will be declared, so that the student can identify them easily. On the other hand, basic functionalities for generating plots, as well as generating random demand curves, will also be provided by the base code, and students should not modify those system modules.

In addition to the functions to be completed by the student, if the student considers it appropriate to implement additional functions for auxiliary purposes, to refactor code, or to facilitate understanding of the system, this is fully allowed. It is worth recalling that it is good programming practice to comment as much as possible (without overdoing it), to facilitate understanding of the code both for the students themselves and for the instructor. However, to avoid potential programming errors, the input/output data types received/returned by the methods to be completed must be taken into account very carefully, in order to avoid consistency problems with the rest of the system that is already implemented.

Students are strongly encouraged to use the Python `Numpy` library for operations with *arrays*, which will provide much better performance than native Python lists, in addition to making the implementation of functions operating on matrices and/or vectors easier. This is a very popular and widely used library that every Python programmer should know and be able to handle.

As previously mentioned in this document, together with the base code, JSON files are provided containing the configuration of different reactors that must be tested by students in order to verify the correct operation of their control systems. Students are reminded that they must expand this test set by including scenarios that verify the robustness of the system. Each of these JSON files has the following structure:

```json
{
    "model": "RBMK",
    "effective_section": 17.6,       // Macroscopic cross-section
    "neutron_flux": 5e13,            // Neutron flux
    "core_volume": 9.42e6,           // Reactor core volume
    "fission_energy": 3.2e-11,       // Energy released by fission
    "probabilities": {
        "decrease": [0.55, 0.20, 0.25],    // -2, -1, 0
        "maintain": [0.95, 0.025, 0.025],  // -1,  0, +1
        "increase": [0.65, 0.25, 0.10]     //  0, +1, +2
    }
}
```

Here it is important to recognize and respect the order in which the probabilities associated with each reactor action are arranged (specified in the comments added to the example JSON). Based on this structure, the student will have to replicate it in order to add any reactors they consider relevant. Finally, it is important to note that the development IDE to be used during the assignment will be *Visual Studio Code*, since the base code contains a `launch.json` file that allows the system to be executed in *debug* mode, automating the passing of arguments to the program and facilitating error debugging. Students are advised to analyze this `launch.json` file and replicate the structure found there in order to automate the execution of different experiments without having to manually change the arguments initially passed to the program. Additionally, the use of *PyCharm* as an alternative development IDE will be allowed.

---

## 4 Evaluation

The following sequence of sections details the different scores associated with each of the tasks the student must perform. In total, the **practical block** accounts for **7 points** of the assignment, and the **report** represents the remaining **3 points**.

### 4.1 MDP modeling

This section is worth a total of **1 point**. Its breakdown is:

- Formally (mathematically) define the MDP to be used in each control iteration. (**0.7 points**)
- Calculate the number of states and actions, as well as the dimensions of the transition and cost matrices. (**0.2 points**)
- Create a graph that visually represents the MDP (**0.1 points**).

It is important to remember that the modeling must be **included in the assignment report** and **not** in a separate document. Figures must be produced using dedicated tools and not by scanning hand-made sketches/drawings.

### 4.2 MDP generation by control iteration

This section is worth a total of **3 points**. Its breakdown is:

- Implement the function that computes matrix **P**. (**0.75 points**)
- Implement the function that computes matrix **C** for each control iteration. (**1.25 points**)
- Integrate both functions into one that solves a control iteration. (**1 point**)

### 4.3 Control loop integration

This section is worth a total of **1.5 points**. Its breakdown is:

- Implement the function that performs the entire control loop to generate the reactor response against the power demand curve. (**1.5 points**)

### 4.4 Implementation of evaluation metrics

This section is worth a total of **0.5 points**. Its breakdown is:

- Implement the MAE. (**0.125 points**)
- Implement the MSE. (**0.125 points**)
- Implement the R². (**0.125 points**)
- Implement the Pearson Correlation. (**0.125 points**)

### 4.5 Experimentation

This section is worth a total of **1 point**. Its breakdown is:

- Test different reactors and include their results in the report. The use of plots and tables in the report will be positively valued. (**1 point**)

### 4.6 Report

The report for the assignment is worth a total of **3 points**. The goal of the report is to document in detail the solution that has been designed and implemented, highlighting the most relevant technical aspects. Its breakdown is:

- Content and explanation of the system. (**2 points**)
- Structure and presentation of the document. (**0.5 points**)
- Description, justification, and learning derived from the use of generative AI. (**0.5 points**)

Special emphasis is placed on the student **meticulously taking care** of the quality of the report, with particular emphasis on clear and formal explanations, as well as its style, aesthetics, and presentation. A good report should be able to explain the developed system without having to rely almost at all on the code. This does not mean that code should be added to the report; the student **must avoid it at all times**. Reports must have at least a **cover page**, **table of contents**, **introduction**, **content**, **experiments**, and **conclusions**, **numbering** the pages except for the cover page. If the student makes use of scientific literature, they must **cite the sources** used. If references are added, the IEEE citation format must be used.
