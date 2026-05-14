# Import required dependencies
import numpy as np
import mdptoolbox
import mdptoolbox.mdp


ACTION_OFFSETS = (
    np.array([-2, -1,  0], dtype=np.int64),  # decrease
    np.array([-1,  0,  1], dtype=np.int64),  # maintain
    np.array([ 0,  1,  2], dtype=np.int64),  # increase
)


class ControlModule:
    def __init__(self):
        """ Dummy constructor to use the Python Class as a namespace """
        pass

    @staticmethod
    def generate_P(probs: np.ndarray,
                   n_states: np.int32,
                   n_actions: np.int32) -> np.ndarray:
        """ Function that generates the probabilities (transition) matrix """
        P = np.zeros(shape=(n_actions, n_states, n_states), dtype=np.float64)

        for a in range(n_actions):
            offsets = ACTION_OFFSETS[a]
            action_probs = probs[a]
            for s in range(n_states):
                dest = np.clip(s + offsets, 0, n_states - 1)
                for d, p in zip(dest, action_probs):
                    P[a, s, d] += p

        return P

    @staticmethod
    def generate_R(demand_t: np.float64,
                   n_states: np.int32,
                   n_actions: np.int32) -> np.ndarray:
        """ Function that generates the rewards (costs) matrix """
        # Lower-bound power associated with each level (state s -> s / n_states).
        levels = np.arange(n_states, dtype=np.float64) / float(n_states)

        # Base cost depends only on the destination state (broadcasts across s).
        base_cost = np.abs(levels - float(demand_t))                # shape (n_states,)

        # Build the cost matrix per action by tiling the per-destination cost.
        C = np.zeros(shape=(n_actions, n_states, n_states), dtype=np.float64)
        # Decrease: penalise destinations strictly below demand
        decrease_mult = np.where(levels < float(demand_t), 2.0, 1.0)
        C[0, :, :] = (base_cost * decrease_mult)[np.newaxis, :]
        # Maintain: no directional penalty
        C[1, :, :] = base_cost[np.newaxis, :]
        # Increase: penalise destinations strictly above demand
        increase_mult = np.where(levels > float(demand_t), 2.0, 1.0)
        C[2, :, :] = (base_cost * increase_mult)[np.newaxis, :]

        # pymdptoolbox maximises rewards; use the negated cost.
        return -C

    @staticmethod
    def control_iteration(P: np.ndarray,
                          demand_t: np.float64,
                          current_state: np.int32,
                          n_states: np.int32,
                          n_actions: np.int32,
                          gamma: np.float64) -> np.int32:
        """ Function that computes one control-iteration """
        R = ControlModule.generate_R(demand_t=demand_t,
                                     n_states=n_states,
                                     n_actions=n_actions)

        vi = mdptoolbox.mdp.ValueIteration(transitions=P,
                                           reward=R,
                                           discount=float(gamma))
        vi.run()

        # vi.policy is a tuple of length n_states with the optimal action per state.
        return np.int32(vi.policy[int(current_state)])

    @staticmethod
    def control_loop(demand: np.ndarray,
                     probs: np.ndarray,
                     n_states: np.int32,
                     n_actions: np.int32,
                     gamma: np.float64) -> np.ndarray:
        """ Function that computes all the required iterations (control-loop) to satisfy the power demand """
        P = ControlModule.generate_P(probs=probs,
                                     n_states=n_states,
                                     n_actions=n_actions)

        # Initialise the reactor at the level closest to the first demand point.
        current_state = int(np.clip(round(float(demand[0]) * n_states),
                                    0, n_states - 1))

        response = np.zeros_like(a=demand, dtype=np.float64)

        for t in range(demand.shape[0]):
            # Decide the optimal action for the current state under the
            # current demand point.
            action = int(ControlModule.control_iteration(P=P,
                                                         demand_t=demand[t],
                                                         current_state=current_state,
                                                         n_states=n_states,
                                                         n_actions=n_actions,
                                                         gamma=gamma))

            # Sample a stochastic outcome according to the reactor's
            # probability distribution for the chosen action.
            offsets = ACTION_OFFSETS[action]
            delta = np.random.choice(a=offsets, p=probs[action])

            # Apply the outcome respecting state-space bounds.
            current_state = int(np.clip(current_state + int(delta),
                                        0, n_states - 1))

            # Store the resulting power level (lower bound of the level).
            response[t] = current_state / float(n_states)

        return response
