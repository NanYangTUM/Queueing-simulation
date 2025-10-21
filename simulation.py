import simpy
import random
import numpy as np
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class FS:
    def __init__(self, env, lambda1, lambda2, mu, gamma, N1, N2):
        self.env = env
        self.server1 = simpy.Resource(env, capacity=1)
        self.server2 = simpy.Resource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)
        self.buffer2 = simpy.Store(env, capacity=N2)
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.mu = mu
        self.gamma = gamma
        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

    def arrival_type1(self):
        while True:
            interarrival_time = random.expovariate(self.lambda1)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type1())

    def arrival_type2(self):
        while True:
            interarrival_time = random.expovariate(self.lambda2)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type2())

    def handle_type1(self):
        arrival_time = self.env.now
        if self.server1.count < 1:
            with self.server1.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < N1:
            self.buffer1.put(arrival_time)
        elif self.server2.count < 1:
            with self.server2.request() as request:
                yield request
                service_time = random.expovariate(self.gamma * self.mu)
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer2.items) < N2:
            self.buffer2.put(arrival_time)
        else:
            pass

    def handle_type2(self):
        arrival_time = self.env.now
        if self.server2.count < 1:
            with self.server2.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < N2:
            self.buffer2.put(arrival_time)
        elif self.server1.count < 1:
            with self.server1.request() as request:
                yield request
                service_time = random.expovariate(self.gamma * self.mu)
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer1.items) < N1:
            self.buffer1.put(arrival_time)
        else:
            pass

    def serve_from_buffer1(self):
        while True:
            if self.server1.count < 1 and len(self.buffer1.items) > 0:
                arrival_time = yield self.buffer1.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time1 += wait_time
                self.customers_waited1 += 1
                with self.server1.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
            yield self.env.timeout(0.1)

    def serve_from_buffer2(self):
        while True:
            if self.server2.count < 1 and len(self.buffer2.items) > 0:
                arrival_time = yield self.buffer2.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time2 += wait_time
                self.customers_waited2 += 1
                with self.server2.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
            yield self.env.timeout(0.1)


def run_FS():
    env = simpy.Environment()
    loss_system = FS(env, lambda1, lambda2, mu, gamma, N1, N2)

    env.process(loss_system.arrival_type1())
    env.process(loss_system.arrival_type2())
    env.process(loss_system.serve_from_buffer1())
    env.process(loss_system.serve_from_buffer2())

    env.run(until=SIM_TIME)

    T = (loss_system.type1_served + loss_system.type2_served) / SIM_TIME
    #     Lq1 = loss_system.total_waiting_time1 / SIM_TIME
    #     Lq2 = loss_system.total_waiting_time2 / SIM_TIME
    Wq1 = loss_system.total_waiting_time1 / loss_system.customers_waited1 if loss_system.customers_waited1 > 0 else 0
    Wq2 = loss_system.total_waiting_time2 / loss_system.customers_waited2 if loss_system.customers_waited2 > 0 else 0
    Wq = (Wq1 + Wq2) / 2

    pi = T - h * Wq - 2 * c * gamma

    return pi

#     print(f'System throughput (T): {T}')
#     print(f'Mean number of customers waiting in front of server 1 (Lq1): {Lq1}')
#     print(f'Mean number of customers waiting in front of server 2 (Lq2): {Lq2}')
#     print(f'Mean waiting time in line for server 1 (Wq1): {Wq1}')
#     print(f'Mean waiting time in line for server 2 (Wq2): {Wq2}')
#     print(f'Mean waiting time in line (Wq): {Wq}')
#     print(f'Profit rate function (π): {pi}')


class PS:
    def __init__(self, env, lambda1, lambda2, mu, gamma, N1, N2):
        self.env = env
        self.server1 = simpy.Resource(env, capacity=1)
        self.server2 = simpy.Resource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)
        self.buffer2 = simpy.Store(env, capacity=N2)
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.mu = mu
        self.gamma = gamma
        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

    def arrival_type1(self):
        while True:
            interarrival_time = random.expovariate(self.lambda1)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type1())

    def arrival_type2(self):
        while True:
            interarrival_time = random.expovariate(self.lambda2)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type2())

    def handle_type1(self):
        arrival_time = self.env.now
        if self.server1.count < 1:
            with self.server1.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < N1:
            self.buffer1.put(arrival_time)
        elif self.server2.count < 1:
            with self.server2.request() as request:
                yield request
                service_time = random.expovariate(self.gamma * self.mu)
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer2.items) < N2:
            self.buffer2.put(arrival_time)
        else:
            pass

    def handle_type2(self):
        arrival_time = self.env.now
        if self.server2.count < 1:
            with self.server2.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < N2:
            self.buffer2.put(arrival_time)
        else:
            pass

    def serve_from_buffer1(self):
        while True:
            if self.server1.count < 1 and len(self.buffer1.items) > 0:
                arrival_time = yield self.buffer1.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time1 += wait_time
                self.customers_waited1 += 1
                with self.server1.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
            yield self.env.timeout(0.1)

    def serve_from_buffer2(self):
        while True:
            if self.server2.count < 1 and len(self.buffer2.items) > 0:
                arrival_time = yield self.buffer2.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time2 += wait_time
                self.customers_waited2 += 1
                with self.server2.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
            yield self.env.timeout(0.1)


def run_PS():
    env = simpy.Environment()
    loss_system = PS(env, lambda1, lambda2, mu, gamma, N1, N2)

    env.process(loss_system.arrival_type1())
    env.process(loss_system.arrival_type2())
    env.process(loss_system.serve_from_buffer1())
    env.process(loss_system.serve_from_buffer2())

    env.run(until=SIM_TIME)

    T = (loss_system.type1_served + loss_system.type2_served) / SIM_TIME
    total_customers_waited = loss_system.customers_waited1 + loss_system.customers_waited2
    total_waiting_time = loss_system.total_waiting_time1 + loss_system.total_waiting_time2
    Wq = total_waiting_time / total_customers_waited if total_customers_waited > 0 else 0

    pi = T - h * Wq - c * gamma

    return pi

#     print(f'System throughput (T): {T}')
#     print(f'Mean waiting time in line (Wq): {Wq}')
#     print(f'Profit rate function (π): {pi}')


class IS:
    def __init__(self, env, lambda1, lambda2, mu, N1, N2):
        self.env = env
        self.server1 = simpy.Resource(env, capacity=1)
        self.server2 = simpy.Resource(env, capacity=1)
        self.buffer1 = simpy.Store(env, capacity=N1)
        self.buffer2 = simpy.Store(env, capacity=N2)
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.mu = mu
        self.type1_served = 0
        self.type2_served = 0
        self.total_waiting_time1 = 0
        self.total_waiting_time2 = 0
        self.customers_waited1 = 0
        self.customers_waited2 = 0

    def arrival_type1(self):
        while True:
            interarrival_time = random.expovariate(self.lambda1)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type1())

    def arrival_type2(self):
        while True:
            interarrival_time = random.expovariate(self.lambda2)
            yield self.env.timeout(interarrival_time)
            self.env.process(self.handle_type2())

    def handle_type1(self):
        arrival_time = self.env.now
        if self.server1.count < 1:
            with self.server1.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type1_served += 1
        elif len(self.buffer1.items) < N1:
            self.buffer1.put(arrival_time)
        else:
            pass

    def handle_type2(self):
        arrival_time = self.env.now
        if self.server2.count < 1:
            with self.server2.request() as request:
                yield request
                service_time = random.expovariate(self.mu)
                yield self.env.timeout(service_time)
                self.type2_served += 1
        elif len(self.buffer2.items) < N2:
            self.buffer2.put(arrival_time)
        else:
            pass

    def serve_from_buffer1(self):
        while True:
            if self.server1.count < 1 and len(self.buffer1.items) > 0:
                arrival_time = yield self.buffer1.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time1 += wait_time
                self.customers_waited1 += 1
                with self.server1.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type1_served += 1
            yield self.env.timeout(0.1)

    def serve_from_buffer2(self):
        while True:
            if self.server2.count < 1 and len(self.buffer2.items) > 0:
                arrival_time = yield self.buffer2.get()
                wait_time = self.env.now - arrival_time
                self.total_waiting_time2 += wait_time
                self.customers_waited2 += 1
                with self.server2.request() as request:
                    yield request
                    service_time = random.expovariate(self.mu)
                    yield self.env.timeout(service_time)
                    self.type2_served += 1
            yield self.env.timeout(0.1)


def run_IS():
    env = simpy.Environment()
    dedicated_system = IS(env, lambda1, lambda2, mu, N1, N2)

    env.process(dedicated_system.arrival_type1())
    env.process(dedicated_system.arrival_type2())
    env.process(dedicated_system.serve_from_buffer1())
    env.process(dedicated_system.serve_from_buffer2())

    env.run(until=SIM_TIME)

    T = (dedicated_system.type1_served + dedicated_system.type2_served) / SIM_TIME
    total_customers_waited = dedicated_system.customers_waited1 + dedicated_system.customers_waited2
    total_waiting_time = dedicated_system.total_waiting_time1 + dedicated_system.total_waiting_time2
    Wq = total_waiting_time / total_customers_waited if total_customers_waited > 0 else 0

    # No flexibility cost since this is a dedicated system
    pi = T - h * Wq

    return pi

#     print(f'System throughput (T): {T}')
#     print(f'Mean waiting time in line (Wq): {Wq}')
#     print(f'Profit rate function (π): {pi}')


# Parameters
lambda1 = 5  # Arrival rate for type 1 customers
k = 0.5      # Ratio for type 2 customers
lambda2 = k * lambda1
mu = 5       # Service rate for dedicated servers
gamma = 0.5  # Service slowdown coefficient for non-dedicated server
N1 = 1       # Buffer size for server 1
N2 = 1       # Buffer size for server 2
h = 0.0        # Waiting cost per unit time
c = 0.0        # Flexibility cost rate

# Simulation time
SIM_TIME = 10000

gap=0.1
LIST=list(np.arange(0, 1+gap, gap))
L=list(itertools.product(LIST,LIST))

Final=[]
for k,gamma in L:
    pi_fs=run_FS()
    pi_ps=run_PS()
    pi_is=run_IS()
    if pi_fs<=pi_ps and pi_ps<=pi_is:
        Final.append((k,gamma,0))
    elif pi_ps<pi_fs and pi_fs<pi_is:
        Final.append((k,gamma,1))
    elif pi_is<pi_fs and pi_fs<pi_ps:
        Final.append((k,gamma,2))
    elif pi_fs<pi_is and pi_is<pi_ps:
        Final.append((k,gamma,3))
    elif pi_is<pi_ps and pi_ps<pi_fs:
        Final.append((k,gamma,4))
    else:
        Final.append((k,gamma,5))


df = pd.DataFrame(Final,columns = ['k','gamma','type'])

colors=['green','lightgreen','blue','lightblue','yellow','lightyellow']

ax=sns.scatterplot(x='k', y='gamma', data=df, hue="type",palette=colors,s=50)

plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)

plt.show()