import numpy as np

# 1) Size the training run
def train_days(work, gpus, flops_per_gpu):
    seconds = work / (gpus * flops_per_gpu)
    return seconds / 86400

def facility_mw(gpus, pue, kw_per_server=10.2):
    servers = gpus / 8
    return servers * kw_per_server / 1000 * pue

# 2) Simulate a run with random failures (all times in minutes)
def goodput(every, mtbf=186, save=1, work=54*1440, seed=0):
    rng = np.random.default_rng(seed)
    done, clock = 0, 0
    fail = rng.exponential(mtbf)
    while done < work:
        block = every + save
        if clock + block <= fail:        # block finished and saved
            clock += block
            done += every
        else:                            # crash: lose this block
            clock = fail
            fail = clock + rng.exponential(mtbf)
    return done / clock

# 3) Put in the numbers, then try checkpoint intervals
if __name__ == "__main__":
    work, speed = 3.8e25, 400e12
    print(f"1 GPU:       {train_days(work, 1, speed)/365:,.0f} years")
    print(f"16,384 GPUs: {train_days(work, 16384, speed):.0f} days")
    print(f"facility:    {facility_mw(16384, 1.09):.1f} MW")
    for every in [2, 5, 10, 19, 40, 90, 180]:
        runs = [goodput(every, seed=s) for s in range(40)]
        print(f"save every {every:3d} min: {np.mean(runs):.0%} useful")
