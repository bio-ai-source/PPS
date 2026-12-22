# Offset-profiled Wald margin test and calibration

To absorb study-wide baseline translations across profiling modalities (for example, whole-cell versus single-nucleus sequencing) while retaining rate identifiability from three non-collinear collections, let $z$ denote the vector of three complex visit means, $C$ the centring operator, and $P_\omega$ the orthogonal projector off the complex span of the constant vector and $(\exp(\mathrm{i}\omega t_k))_k$.

With the source-calibrated shape allowance $\eta = 0.6283$, the signed lack-of-fit margin is $\|P_\omega z\| - \eta\|Cz\|$. Its standard error is propagated from the three independent visit sampling covariances via the exact complex gradient $P_\omega z / \|P_\omega z\| - \eta C z / \|Cz\|$. A rotating candidate rate $\omega$ is accepted whenever the margin is nonpositive or within 1.96 estimated standard errors, paired with a four-degree-of-freedom heteroscedastic generalized least-squares common-mean test that retains all candidates when a constant mean fits.

Gaussian calibration (`calibrate.py`, 10,000 independent draws per setting across regular and irregular three-visit calendars, equal and unequal visit covariances, and 300/600-cell budgets) verifies 94.65--95.42\% retention under a constant mean and 96.25--96.89\% retention on the shape boundary.
