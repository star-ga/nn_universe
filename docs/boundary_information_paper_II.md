# Boundary information in finite causal computational networks

Paper II working draft. This derivation addresses observer access in finite stochastic systems. Independent external review and a second implementation remain open.

## Generative model and observation

Number vertices in topological order. Fix exogenous inputs or give them a parameter-independent distribution. Each vertex samples a binary state from a strictly positive conditional kernel given its parents. Their product defines the joint mass. Summing in reverse order eliminates one normalized kernel at a time. The same elimination gives the induced law on any ancestral set. Logistic biases perturb a base probability \(p\) as \(\mathrm{logistic}(\mathrm{logit}(p)+b)\). Shared biases sum the local score contributions. All experimental configurations specify the coordinates and which vertices an observer can see. “Internal” below means access to the entire trajectory, a strong observation assumption.

Given full data \(X\) with score \(S=\partial_\theta\log p_\theta(X)\), let \(Y\) be a parameter-independent stochastic readout of \(X\). Differentiating its marginal gives \(S_Y=E[S\mid Y]\). All sums are finite here. For continuous models require a common dominating measure, parameter-independent support or adequate boundary control, differentiation under the integral, and square-integrable scores. The orthogonal projection in score space gives
\[
F_X-F_Y=E[(S-E[S|Y])(S-E[S|Y])^\top]\succeq0.
\]
Equality in a tangent direction holds precisely when its score is measurable from the readout. This is the expected-information version of the missing-information principle. A parameter-dependent readout contributes its own score. For nested readouts losses telescope. A finite output alphabet of size \(m\) bounds rank by \(m-1\) since the probability derivatives sum to zero. Rank concerns first-order local identification. It does not count distinguishable global histories. See [Louis (1982)](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x).

On the tangent space modulo \(\ker F_X\), the quadratic forms \((F_Y,F_X)\) give a generalized spectrum in \([0,1]\). The kernel inclusion follows from the inequality, so the forms descend and \(F_X\) is positive definite there. An invertible parameter change conjugates the pencil by congruence and preserves the spectrum. This supplies a justified statistical reference for *relative observability* at regular points. Global quotient smoothness requires constant rank and regular equivalence classes. Singular strata require separate treatment. No physical metric is postulated.

## The binary chain

Set \(X_0=0\). At zero bias the two transition probabilities for state 1 are \(1/4,3/4\). Write \(p_i=1/4+X_{i-1}/2\). The local score \(S_i=X_i-p_i\) has conditional mean zero and conditional variance \(3/16\). For \(i<j\), \(S_i\) is measurable before step \(j\); iterated expectation gives \(E[S_iS_j]=0\). Thus \(F_X=(3/16)I_L\) for untied local biases. Every internal diagonal entry is identical for all depths.

Write \(q_i=P(X_i=1)=(1-2^{-i})/2\). For bias \(b_i\) the initial derivative is \(3/16\) and subsequent transitions multiply it by \(1/2\). With \(g_i=(3/16)2^{-(L-i)}\) the endpoint form is \(F_Y=gg^\top/[q_L(1-q_L)]\). It has rank one. Moreover its **only nonzero generalized eigenvalue is exactly one**. Indeed
\[
X_L-q_L=\sum_{i=1}^L2^{-(L-i)}S_i .
\]
This identifiable score direction survives without loss, despite complete loss along \(L-1\) independent directions. The trace divided by dimension is \(1/L\); the maximum fraction is one. Information about one early local bias decays as \(4^{-(L-i)}\) at fixed endpoint variance. With one shared bias, pull both forms back along the all-ones vector. The relative information is \(3(1-2^{-L})/[L(1+2^{-L})]\). Both ranks are one, although the fraction tends to zero. Boundary rank alone misses this distinction.

## General contraction

For a regular binary channel independent of the parameter, let \(a=P(Y=1|X=0), b=P(Y=1|X=1), p=P(X=1), q=a+(b-a)p\), with interior \(p,q\). The transported input direction has Fisher retention
\[
\eta(p)=\frac{(b-a)^2p(1-p)}{q(1-q)}\leq 1 .
\]
The denominator equals \((b-a)^2p(1-p)+E[\operatorname{Var}(Y|X)]\). Along a chain, retention for a perturbation injected upstream is the product of the local factors evaluated at their propagated marginals. Taking an upper bound over the admissible input probabilities gives a bound on every such direction. Stationary symmetric noise with flip probability \(e\) gives \((1-2e)^2\) per channel at \(p=1/2\). Uniform strict contraction requires an upper bound below one. A fresh bias at every transition changes the tangent space and prevents applying the product to the whole parameter vector. For general finite channels, conditional expectation on centered \(L^2\) is the transfer operator. Its squared operator norm bounds retained information; a spectral gap of a stationary reversible transition controls centered functions in its stationary measure, subject to controlling the largest absolute nontrivial eigenvalue.

## Independent computational checks and controls

The enumeration implementation accumulates rational joint masses and scores over every path and computes both the marginal matrix and the residual covariance directly. A separate scalar recursion supplies the chain derivatives. At lengths 1 through 8 the matrices agree exactly for both parameter-sharing conventions. The four-node stochastic diamond gives ranks 4, 2, 1 and 0 for the full trajectory, middle pair, final bit and constant boundary. The complete rational matrices are in the research receipt. No random seeds or matrix-rank tolerances enter these checks.

A strictly discrete control uses independent bits and deterministic XOR gates. A uniform input pair has four internal histories and two parity outcomes. There is no differentiable gate parameter. For such a circuit use counting, exact transition probabilities or bit-flip influence. If an external Bernoulli noise parameter is introduced, Fisher is with respect to that declared probability. The soft-gate V4/V6 examples instead accept real inputs or have real gate weights.

A quantum diamond candidate explicitly assumes a qubit Hilbert space, Born measurement and isometries. Fork via \(|0\rangle\mapsto |00\rangle,\ |1\rangle\mapsto|11\rangle\); join by the inverse on that code subspace. For input \((|0\rangle+e^{i\phi}|1\rangle)/\sqrt2\), the full pure-state phase Fisher is \(4(\langle\dot\psi|\dot\psi\rangle-|\langle\psi|\dot\psi\rangle|^2)=1\). Either single arm has density \(I/2\) and zero phase information. A joint parity-in-X-basis measurement has probabilities \((1\pm\cos\phi)/2\) and attains unit classical Fisher at regular phases. This is an information-theoretic control with imposed quantum kinematics. Dynamical emergence, Bell tests, no-signaling derivation and spacetime geometry remain independent obligations.
