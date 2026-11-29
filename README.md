# PDC-A4-23F-0700: Parallel Performance Analyzer

## Description

A small benchmarking harness that measures how well a **Monte-Carlo estimation of π** scales when
parallelised with Python `multiprocessing`, and turns the raw timings into standard parallel-computing
metrics (speedup, efficiency, cost, total overhead, serial fraction) and plots.

**Chosen workload: Option 3 - Monte-Carlo estimation of π with n samples.**
Random points are thrown into the unit square; π ≈ 4 × (points with x² + y² ≤ 1) / n.

* **Serial version (T_S):** one process, vectorised NumPy, in-place buffers, 2¹⁶-sample batches
  (batch size was tuned; it is the fastest variant I measured).
* **Parallel version:** `multiprocessing.Pool(p)`; n is split evenly across p workers, each with an
  **independent RNG stream** (`SeedSequence.spawn`) so workers never reuse random numbers. The worker pool is
  created and warmed up once per p (its one-time start-up cost is measured and printed separately); each timed
  run includes sending the work to the workers, the computation, and collecting and summing the results.
* Both versions use the **same kernel**, so speedup reflects parallelism rather than a weak baseline.

## Machine specs

| Item | Value |
|---|---|
| CPU model | AMD Ryzen 5 5500U (AMD64 Family 23 Model 104) |
| Cores / threads | 6 physical cores / 12 logical threads |
| RAM | 16 GB |
| OS | Windows 11 |
| Python | 3.14.3 |

## Install and run (one command)

```bash
pip install -r requirements.txt
python src/main.py          # benchmark -> metrics -> plots (add --quick for a seconds-long smoke test)
```

Pipeline: `src/main.py` → `results/raw_timings.csv` → `src/metrics.py` → `results/metrics.csv` →
`src/plot.py` → `figures/*.png`. Settings: n = 10⁶, 10⁷, 10⁸; p = 1, 2, 4, 8; 5 repeats each (median used).

## Results

```
           n  p    T_S(s)    T_P(s)  Speedup  Effic.   Cost(s)    T_o(s)       f
--------------------------------------------------------------------------------
   1,000,000  1    0.0157    0.0175     0.89    0.89    0.0175    0.0019     n/a
   1,000,000  2    0.0157    0.0113     1.38    0.69    0.0226    0.0070   0.447
   1,000,000  4    0.0157    0.0095     1.64    0.41    0.0381    0.0225   0.479
   1,000,000  8    0.0157    0.0102     1.53    0.19    0.0816    0.0659   0.602

  10,000,000  1    0.1529    0.1536     1.00    1.00    0.1536    0.0007     n/a
  10,000,000  2    0.1529    0.0918     1.67    0.83    0.1836    0.0307   0.201
  10,000,000  4    0.1529    0.0618     2.47    0.62    0.2472    0.0943   0.206
  10,000,000  8    0.1529    0.0561     2.72    0.34    0.4491    0.2962   0.277

 100,000,000  1    1.6059    1.5735     1.02    1.02    1.5735   -0.0324     n/a
 100,000,000  2    1.6059    0.9232     1.74    0.87    1.8464    0.2405   0.150
 100,000,000  4    1.6059    0.5008     3.21    0.80    2.0031    0.3972   0.082
 100,000,000  8    1.6059    0.4207     3.82    0.48    3.3655    1.7596   0.157

Bonus - problem size needed to keep E >= 0.6 (model: T_S = 1.605e-08*n, T_o = a + b*n)
  p      a (s)   b (s/sample)   n needed for E >= 0.6
  1     0.0032     -3.550e-10   ~287,988 samples
  2     0.0059      2.347e-09   ~701,759 samples
  4     0.0376      3.615e-09   ~5,304,048 samples
  8     0.0870      1.676e-08   not reachable (overhead grows as fast as work)
As p doubles, required n grows: p=2: 701,759, p=4: 5,304,048
```

Pool start-up (one-time, excluded from the timings): 1.01 s (p = 1), 0.71 s (p = 2), 0.73 s (p = 4), 0.89 s (p = 8).

Note: the tiny negative overhead at p = 1 (n = 10⁸) is timing noise: with one worker the parallel run takes essentially the same time as the serial run.

## Figures

![Execution time vs p](figures/execution_time_vs_p.png)
![Speedup vs p](figures/speedup_vs_p.png)
![Efficiency vs p](figures/efficiency_vs_p.png)
![Total overhead vs p](figures/overhead_vs_p.png)
![Dashboard](figures/dashboard.png)

## Analysis

**Speedup and parallel fraction.** For the largest problem (n = 10⁸) the speedup grew from 1.02 at p = 1 to 1.74, 3.21 and 3.82 at p = 2, 4 and 8, which is clearly below the ideal linear speedup S = p. The serial fraction from Amdahl's law, f = (1/S − 1/p)/(1 − 1/p), stayed between 0.08 and 0.16 for n = 10⁸, which means roughly 84–92% of the program runs in parallel. Amdahl's law then bounds the maximum speedup at 1/f, about 6–12, so the curve bends away from the ideal line as p grows.

**Efficiency trends.** Efficiency E = S/p decreased as p increased (1.02, 0.87, 0.80, 0.48 for n = 10⁸). Larger problems kept higher efficiency: at p = 8 it was 0.19 for n = 10⁶, 0.34 for n = 10⁷ and 0.48 for n = 10⁸. This is because the fixed cost of communication is amortised over more useful work. For n = 10⁶ the whole serial run takes only 16 ms, so extra workers could not help; speedup peaked at p = 4 (1.64) and fell at p = 8 (1.53).

**Overhead sources.** Total overhead T_o = p·T_P − T_S grew with p (for n = 10⁸ from 0.24 s at p = 2 to 1.76 s at p = 8). Its sources are: distributing the tasks and gathering the results between processes (inter-process communication and serialisation), process scheduling, load imbalance, and memory/cache contention. In addition, the pool start-up cost (0.7–1.0 s per pool on Windows, where processes are spawned rather than forked) was measured separately because it is paid only once. Using p = 8 workers on a CPU with 6 physical cores also means that workers share cores through hyper-threading, so the last doubling of p gives little gain.

**Scalability limits.** The implementation scales well up to the number of physical cores but not beyond it. The isoefficiency estimate showed that keeping E ≥ 0.6 needs roughly 0.7 million samples at p = 2 and 5.3 million at p = 4, while it was not reachable at p = 8 on this machine. So the problem size must grow as p doubles to keep efficiency constant. Because Monte-Carlo estimation is embarrassingly parallel (communication only at the final reduction), it is a good fit for parallel hardware, and the remaining loss comes from overhead and the hardware limit, not from the algorithm.

## Repository layout

```
src/main.py      benchmark driver (serial + parallel implementations), runs everything end to end
src/metrics.py   speedup / efficiency / cost / overhead / serial fraction + isoefficiency estimate
src/plot.py      generates all figures
results/         raw_timings.csv, metrics.csv
figures/         generated plots
```
