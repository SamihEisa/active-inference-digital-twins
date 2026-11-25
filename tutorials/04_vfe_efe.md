# Tutorial 4 — Deriving variational free energy and expected free energy

**Learning goal:** derive the core mathematical identities, clearly separating observed-data inference from future-oriented planning.

## 1. Variational free energy (VFE)

Let \(o\) be a realized observation and \(s\) a latent state. Introduce a trial posterior \(Q(s)\). Define

\[
F[Q]=\mathbb E_{Q(s)}
[\ln Q(s)-\ln P(o,s)].
\]

Using Bayes' rule \(P(o,s)=P(s\mid o)P(o)\),

\[
F[Q]=D_{\rm KL}\big(Q(s)\Vert P(s\mid o)\big)-\ln P(o).
\]

Because KL divergence is nonnegative, \(F[Q]\ge -\ln P(o)\), with equality when \(Q(s)=P(s\mid o)\). Thus optimizing VFE yields an approximate Bayesian posterior and minimizes a bound on the surprise of **observed** data.

### Numerical verification

```python
import numpy as np
from active_dt_tutorial import kl_divergence, variational_free_energy
prior = np.array([.2, .5, .3])
likelihood_observed = np.array([.9, .4, .1])
evidence = prior @ likelihood_observed
posterior = prior * likelihood_observed / evidence
q = np.array([.5, .4, .1])
F = variational_free_energy(q, prior, likelihood_observed)
assert np.isclose(F, kl_divergence(q, posterior) - np.log(evidence))
print("VFE:", F, "negative log evidence:", -np.log(evidence))
```

## 2. Predictive model for a proposed future policy

For an action sequence \(\pi\), consider \(Q(s_\tau,o_\tau\mid\pi)=Q(s_\tau\mid\pi)P(o_\tau\mid s_\tau,\pi)\). Introduce **normalized preferred future outcome probabilities** \(P_{\rm pref}(o_\tau)\).

An often-used EFE decomposition under the corresponding preference-augmented generative model and matching predictive/posterior approximations is

\[
G_\tau(\pi)=
-\mathbb E_{Q(o_\tau\mid\pi)}\ln P_{\rm pref}(o_\tau)
-I_Q(S_\tau;O_\tau\mid\pi).
\]

- The first term is **expected negative log preference** (pragmatic value / extrinsic cost).
- The second is **expected information gain** (epistemic value).
- This expression is **not** a universal identity for arbitrary definitions of EFE; posterior-approximation mismatch and model choices can introduce additional terms.

## 3. Equivalence to risk plus ambiguity

Because \(I(S;O)=H[Q(O)]-H[Q(O\mid S)]\), we can rearrange:

\[
G_\tau(\pi)=
D_{\rm KL}\big(Q(O_\tau\mid\pi)\Vert P_{\rm pref}(O_\tau)\big)
+\mathbb E_{Q(S_\tau\mid\pi)}H[P(O_\tau\mid S_\tau,\pi)].
\]

The first term, **risk**, penalizes mismatch between expected and preferred outcomes. The second, **ambiguity**, penalizes observations that remain uncertain even if the hidden state were known.

The derivation:
\[
-\mathbb E_Q\ln P_{\rm pref}(O)
-I(S;O)
=-\mathbb E_Q\ln P_{\rm pref}(O)-H(O)+H(O\mid S)
=D_{\rm KL}(Q(O)\Vert P_{\rm pref}(O))+H(O\mid S).
\]

## 4. Important modeling cautions

1. Outcome preferences are not interchangeable with hidden-state preferences without redefining the objective.
2. If a diagnostic readout is preferred to be Healthy-like, a **truthful** Damaged-like inspection can become spuriously penalized. Tutorial 6 separates diagnostic and physical modalities.
3. Adding a maintenance/action cost is useful engineering, but must be specified explicitly; it does not come for free from the EFE identity.
4. Negative values of the preference-minus-information objective are possible; it is not an ordinary nonnegative divergence by itself.

**Exercises:** derive the identity with a two-state likelihood; prove the KL term is nonnegative; compare the VFE of an arbitrary \(Q\) with that of the exact Bayesian posterior.
