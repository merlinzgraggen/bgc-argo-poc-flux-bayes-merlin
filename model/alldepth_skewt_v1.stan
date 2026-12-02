// alldepth_skewt_v1.stan
// ln F ~ Jones-Faddy skew-t(mu, sigma, a, b), mu = x beta, ln sigma = x gamma.
// Works for one depth or all depths: only the number of columns p of x changes.
// a and b set the two tails: the right tail falls like |t|^-(2a+1), the left like |t|^-(2b+1).
// a = b gives a symmetric Student-t; a > b gives a longer right tail (expected for POC flux).
functions {
  real jf_skew_t_lpdf(vector y, vector mu, vector sigma, real a, real b) {
    vector[num_elements(y)] t = (y - mu) ./ sigma;
    vector[num_elements(y)] r = sqrt(a + b + square(t));
    real log_norm = (a + b - 1) * log2() + lbeta(a, b) + 0.5 * log(a + b);
    return sum((a + 0.5) * log1p(t ./ r) + (b + 0.5) * log1m(t ./ r) - log(sigma)) - num_elements(y) * log_norm;
  }
}
data {
  int<lower=1> N;
  int<lower=1> p;
  vector[N] y;      // ln flux
  matrix[N, p] x;   // first column 1, predictors standardized
}
parameters {
  vector[p] beta;
  vector[p] gamma;
  real<lower=0.5> a;   // right tail
  real<lower=0.5> b;   // left tail
}
model {
  beta ~ normal(0, 5);
  gamma ~ normal(0, 2);
  a ~ gamma(2, 0.1);
  b ~ gamma(2, 0.1);
  y ~ jf_skew_t(x * beta, exp(x * gamma), a, b);
}
