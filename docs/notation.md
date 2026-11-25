# Notation and matrix conventions

| Symbol | Meaning |
|---|---|
| \(S_t\) | hidden physical state at time \(t\) |
| \(O_t\) | observable outcome |
| \(A_{o,s}\) | likelihood \(P(O=o\mid S=s)\), **column-stochastic** |
| \(B^a_{s',s}\) | controlled transition \(P(S_{t+1}=s'\mid S_t=s,a)\) |
| \(b_t\) | belief over hidden states; column vector |
| \(Q\) | approximate posterior or predictive distribution, context-specific |
| \(P_{\rm pref}(o)\) | normalized preferred outcome distribution |
| \(F[Q]\) | variational free energy conditioned on observed data |
| \(G(\pi)\) | expected free energy under a specified future generative model |
| \(I(S;O)\) | mutual information (nats) |
| \(H(P)\) | Shannon entropy (nats) |
| \(\pi\) | sequence of actions (open-loop) or general policy (context-specific) |
| \(c(a)\) | action cost |

**Use natural logs.** \(0\log 0=0\) in entropy; KL is infinite when \(p>0\) where \(q=0\). The code intentionally rejects unequal KL array shapes rather than broadcasting.

**Distinguish inference and planning:** VFE conditions on *observed* data; EFE evaluates possible *future* outcomes. A factorized observation model may require explicit definition of preferences across joint modalities.
