import simpy
import numpy as np
import multiprocessing
import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import psutil

# =============================================================================
# Custom Resource: FreeResource with when_free() event.
# =============================================================================
class FreeResource(simpy.Resource):
    def __init__(self, env, capacity=1):
        self.env = env  # Save the simulation environment
        super().__init__(env, capacity=capacity)
        self.free_event = env.event()
        if self.count == 0:
            self.free_event.succeed()

    def when_free(self):
        if self.count == 0:
            evt = self.env.event()
            evt.succeed()
            return evt
        else:
            return self.free_event

    def release(self, req):
        result = super().release(req)
        if self.count == 0:
            if not self.free_event.triggered:
                self.free_event.succeed()
            self.free_event = self.env.event()
        return result

# =============================================================================
# FS: Full Sharing
# =============================================================================
class FS:
    def __init__(self, env, gamma, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2):
        self.env = env
        self.server1 = FreeResource(env, capacity=1)
        self.server2 = FreeResource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)  # for type1 only
        self.buffer2 = simpy.Store(env, capacity=N2)  # for type2 only

        self.gamma = gamma
        self.N1 = N1
        self.N2 = N2

        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

        self.arr_times1 = arr_times1
        self.arr_times2 = arr_times2
        self.serv_times1 = serv_times1
        self.serv_times2 = serv_times2
        self.idx1 = 0
        self.idx2 = 0

    def arrival_type1(self, SIM_TIME):
        while self.idx1 < len(self.arr_times1):
            inter_arr = self.arr_times1[self.idx1]
            serv_t = self.serv_times1[self.idx1]
            self.idx1 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type1(self.env.now, serv_t))

    def arrival_type2(self, SIM_TIME):
        while self.idx2 < len(self.arr_times2):
            inter_arr = self.arr_times2[self.idx2]
            serv_t = self.serv_times2[self.idx2]
            self.idx2 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type2(self.env.now, serv_t))

    def handle_type1(self, arrival_time, service_time):
        if self.server1.count == 0:
            with self.server1.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < self.N1:
            yield self.buffer1.put((arrival_time, service_time))
            self.env.process(self.serve_type1_from_buffer())
        else:
            pass  # Customer lost

    def handle_type2(self, arrival_time, service_time):
        if self.server2.count == 0:
            with self.server2.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < self.N2:
            yield self.buffer2.put((arrival_time, service_time))
            self.env.process(self.serve_type2_from_buffer())
        else:
            pass

    def serve_type1_from_buffer(self):
        arrival_time, service_time = yield self.buffer1.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time1 += wait_time
        self.customers_waited1 += 1
        while True:
            if self.server1.count == 0:
                with self.server1.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
                break
            elif (self.server2.count == 0) and (len(self.buffer2.items) == 0):
                with self.server2.request() as req:
                    yield req
                    yield self.env.timeout(service_time / self.gamma if self.gamma > 0 else 1e9)
                    self.type1_served += 1
                break
            else:
                ev1 = self.server1.when_free()
                ev2 = self.server2.when_free()
                yield self.env.any_of([ev1, ev2, self.env.timeout(0.001)])

    def serve_type2_from_buffer(self):
        arrival_time, service_time = yield self.buffer2.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time2 += wait_time
        self.customers_waited2 += 1
        while True:
            if self.server2.count == 0:
                with self.server2.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
                break
            elif (self.server1.count == 0) and (len(self.buffer1.items) == 0):
                with self.server1.request() as req:
                    yield req
                    yield self.env.timeout(service_time / self.gamma if self.gamma > 0 else 1e9)
                    self.type2_served += 1
                break
            else:
                ev1 = self.server1.when_free()
                ev2 = self.server2.when_free()
                yield self.env.any_of([ev1, ev2, self.env.timeout(0.001)])

# =============================================================================
# PS: Partial Sharing
# =============================================================================
class PS:
    """
    - Type1: served by server1; if busy and buffer2 empty, may use server2 (scaled).
    - Type2: served only by server2.
    """
    def __init__(self, env, gamma, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2):
        self.env = env
        self.server1 = FreeResource(env, capacity=1)
        self.server2 = FreeResource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)
        self.buffer2 = simpy.Store(env, capacity=N2)

        self.gamma = gamma
        self.N1 = N1
        self.N2 = N2

        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

        self.arr_times1 = arr_times1
        self.arr_times2 = arr_times2
        self.serv_times1 = serv_times1
        self.serv_times2 = serv_times2
        self.idx1 = 0
        self.idx2 = 0

    def arrival_type1(self, SIM_TIME):
        while self.idx1 < len(self.arr_times1):
            inter_arr = self.arr_times1[self.idx1]
            serv_t = self.serv_times1[self.idx1]
            self.idx1 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type1(self.env.now, serv_t))

    def arrival_type2(self, SIM_TIME):
        while self.idx2 < len(self.arr_times2):
            inter_arr = self.arr_times2[self.idx2]
            serv_t = self.serv_times2[self.idx2]
            self.idx2 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type2(self.env.now, serv_t))

    def handle_type1(self, arrival_time, service_time):
        if self.server1.count == 0:
            with self.server1.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < self.N1:
            yield self.buffer1.put((arrival_time, service_time))
            self.env.process(self.serve_type1_from_buffer())
        else:
            pass

    def handle_type2(self, arrival_time, service_time):
        if self.server2.count == 0:
            with self.server2.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < self.N2:
            yield self.buffer2.put((arrival_time, service_time))
            self.env.process(self.serve_type2_from_buffer())
        else:
            pass

    def serve_type1_from_buffer(self):
        arrival_time, service_time = yield self.buffer1.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time1 += wait_time
        self.customers_waited1 += 1
        while True:
            if self.server1.count == 0:
                with self.server1.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
                break
            elif (self.server2.count == 0) and (len(self.buffer2.items) == 0):
                with self.server2.request() as req:
                    yield req
                    yield self.env.timeout(service_time / self.gamma if self.gamma > 0 else 1e9)
                    self.type1_served += 1
                break
            else:
                ev1 = self.server1.when_free()
                ev2 = self.server2.when_free()
                yield self.env.any_of([ev1, ev2, self.env.timeout(0.001)])

    def serve_type2_from_buffer(self):
        arrival_time, service_time = yield self.buffer2.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time2 += wait_time
        self.customers_waited2 += 1
        while True:
            if self.server2.count == 0:
                with self.server2.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
                break
            else:
                ev2 = self.server2.when_free()
                yield self.env.any_of([ev2, self.env.timeout(0.001)])

# =============================================================================
# IS: Isolated Servers
# =============================================================================
class IS:
    """
    - Type1 uses only server1/buffer1.
    - Type2 uses only server2/buffer2.
    """
    def __init__(self, env, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2):
        self.env = env
        self.server1 = FreeResource(env, capacity=1)
        self.server2 = FreeResource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)
        self.buffer2 = simpy.Store(env, capacity=N2)

        self.N1 = N1
        self.N2 = N2

        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

        self.arr_times1 = arr_times1
        self.arr_times2 = arr_times2
        self.serv_times1 = serv_times1
        self.serv_times2 = serv_times2
        self.idx1 = 0
        self.idx2 = 0

    def arrival_type1(self, SIM_TIME):
        while self.idx1 < len(self.arr_times1):
            inter_arr = self.arr_times1[self.idx1]
            serv_t = self.serv_times1[self.idx1]
            self.idx1 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type1(self.env.now, serv_t))

    def arrival_type2(self, SIM_TIME):
        while self.idx2 < len(self.arr_times2):
            inter_arr = self.arr_times2[self.idx2]
            serv_t = self.serv_times2[self.idx2]
            self.idx2 += 1
            if self.env.now + inter_arr > SIM_TIME:
                break
            yield self.env.timeout(inter_arr)
            self.env.process(self.handle_type2(self.env.now, serv_t))

    def handle_type1(self, arrival_time, service_time):
        if self.server1.count == 0:
            with self.server1.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < self.N1:
            yield self.buffer1.put((arrival_time, service_time))
            self.env.process(self.serve_type1_from_buffer())
        else:
            pass

    def handle_type2(self, arrival_time, service_time):
        if self.server2.count == 0:
            with self.server2.request() as req:
                yield req
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < self.N2:
            yield self.buffer2.put((arrival_time, service_time))
            self.env.process(self.serve_type2_from_buffer())
        else:
            pass

    def serve_type1_from_buffer(self):
        arrival_time, service_time = yield self.buffer1.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time1 += wait_time
        self.customers_waited1 += 1
        while True:
            if self.server1.count == 0:
                with self.server1.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
                break
            else:
                ev1 = self.server1.when_free()
                yield self.env.any_of([ev1, self.env.timeout(0.001)])

    def serve_type2_from_buffer(self):
        arrival_time, service_time = yield self.buffer2.get()
        wait_time = self.env.now - arrival_time
        self.total_waiting_time2 += wait_time
        self.customers_waited2 += 1
        while True:
            if self.server2.count == 0:
                with self.server2.request() as req:
                    yield req
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
                break
            else:
                ev2 = self.server2.when_free()
                yield self.env.any_of([ev2, self.env.timeout(0.001)])

# =============================================================================
# RUN FUNCTIONS
# =============================================================================
def run_FS(k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1):
    num_arrivals2 = int(k * len(arr_times1))
    arr_times2 = arr_times1[:num_arrivals2] / (k if k > 0 else 1e9)
    random.shuffle(arr_times2)
    serv_times2 = serv_times1[:num_arrivals2]

    env = simpy.Environment()
    system = FS(env, gamma, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2)
    env.process(system.arrival_type1(SIM_TIME))
    env.process(system.arrival_type2(SIM_TIME))
    env.run(until=SIM_TIME)

    T = (system.type1_served + system.type2_served) / SIM_TIME
    total_wait = system.total_waiting_time1 + system.total_waiting_time2
    pi = T - h * total_wait - 2 * c * gamma
    return pi

def run_PS(k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1):
    num_arrivals2 = int(k * len(arr_times1))
    arr_times2 = arr_times1[:num_arrivals2] / (k if k > 0 else 1e9)
    random.shuffle(arr_times2)
    serv_times2 = serv_times1[:num_arrivals2]

    env = simpy.Environment()
    system = PS(env, gamma, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2)
    env.process(system.arrival_type1(SIM_TIME))
    env.process(system.arrival_type2(SIM_TIME))
    env.run(until=SIM_TIME)

    T = (system.type1_served + system.type2_served) / SIM_TIME
    total_wait = system.total_waiting_time1 + system.total_waiting_time2
    pi = T - h * total_wait - c * gamma
    return pi

def run_IS(k, lambda1, mu, N1, N2, SIM_TIME, h, arr_times1, serv_times1):
    num_arrivals2 = int(k * len(arr_times1))
    arr_times2 = arr_times1[:num_arrivals2] / (k if k > 0 else 1e9)
    random.shuffle(arr_times2)
    serv_times2 = serv_times1[:num_arrivals2]

    env = simpy.Environment()
    system = IS(env, N1, N2, arr_times1, arr_times2, serv_times1, serv_times2)
    env.process(system.arrival_type1(SIM_TIME))
    env.process(system.arrival_type2(SIM_TIME))
    env.run(until=SIM_TIME)

    T = (system.type1_served + system.type2_served) / SIM_TIME
    total_wait = system.total_waiting_time1 + system.total_waiting_time2
    pi = T - h * total_wait
    return pi

# =============================================================================
# MULTIPROCESSING
# =============================================================================
def worker(args):
    k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1 = args
    pi_fs = run_FS(k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1)
    pi_ps = run_PS(k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1)
    pi_is = run_IS(k, lambda1, mu, N1, N2, SIM_TIME, h, arr_times1, serv_times1)
    return (k, gamma, pi_fs, pi_ps, pi_is)

def run_simulation_parallel(lambda1, mu, N1, N2, SIM_TIME, h, c,
                            k_values, gamma_values, arr_times1, serv_times1):
    param_combinations = [
        (k, gamma, lambda1, mu, N1, N2, SIM_TIME, h, c, arr_times1, serv_times1)
        for k in k_values for gamma in gamma_values
    ]
    with multiprocessing.Pool(processes=8) as pool:
        results = pool.map(worker, param_combinations)
    return results

def extract_max_pairs(results):
    max_values = {}
    for (k, gamma, pi_fs, pi_ps, pi_is) in results:
        best_pi = max(pi_fs, pi_ps, pi_is)
        if k not in max_values or best_pi > max_values[k][1]:
            max_values[k] = (gamma, best_pi)
    max_pairs = [[k, v[0]] for k, v in max_values.items()]
    return max_pairs

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # For testing, set very short simulation time and small grid.
    lambda1 = 1.0
    mu = 1.0
    N1, N2 = 1, 1
    SIM_TIME = 1000   # Very short simulation time for testing.
    h = 0.0
    c = 0.0

    num_arr1 = int(SIM_TIME * lambda1)
    arr_times1 = np.random.exponential(scale=1.0/lambda1, size=num_arr1)
    serv_times1 = np.random.exponential(scale=1.0/mu, size=num_arr1)

    # Use a small parameter grid.
    k_values = np.linspace(0.5, 1.0, 3)     # e.g., 3 points: 0.5, 0.75, 1.0
    gamma_values = np.linspace(0.0, 1.0, 3)   # e.g., 3 points: 0.0, 0.5, 1.0

    results = run_simulation_parallel(lambda1, mu, N1, N2, SIM_TIME, h, c,
                                      k_values, gamma_values, arr_times1, serv_times1)

    Final = []
    for (k, gamma, pi_fs, pi_ps, pi_is) in results:
        sorted_vals = sorted([(pi_fs, 'fs'), (pi_ps, 'ps'), (pi_is, 'is')], key=lambda x: x[0])
        fs_rank = sorted_vals.index((pi_fs, 'fs'))
        ps_rank = sorted_vals.index((pi_ps, 'ps'))
        is_rank = sorted_vals.index((pi_is, 'is'))
        ranks = (fs_rank, ps_rank, is_rank)
        if ranks == (0,1,2):
            Final.append((k, gamma, 0))
        elif ranks == (1,0,2):
            Final.append((k, gamma, 1))
        elif ranks == (2,0,1):
            Final.append((k, gamma, 2))
        elif ranks == (0,2,1):
            Final.append((k, gamma, 3))
        elif ranks == (1,2,0):
            Final.append((k, gamma, 5))
        else:
            Final.append((k, gamma, 4))

    df = pd.DataFrame(Final, columns=['k', 'gamma', 'type'])
    List0 = ['green', 'lightgreen', 'blue', 'lightblue', 'yellow', 'lightyellow']
    used_types = sorted(df['type'].unique())
    palette = {t: List0[t] for t in used_types}

    max_pairs = extract_max_pairs(results)
    df_max = pd.DataFrame(max_pairs, columns=['k', 'gamma'])

    plt.figure(figsize=(10,6))
    sns.scatterplot(data=df, x='k', y='gamma', hue='type', palette=palette, s=50)
    plt.scatter(df_max['k'], df_max['gamma'], color='black', marker='o', s=50, label='Max')
    plt.title('Comparison of pi Values for Different Systems')
    plt.xlabel('k')
    plt.ylabel('gamma')
    plt.legend(bbox_to_anchor=(1.02,1), loc=2)
    plt.show()
