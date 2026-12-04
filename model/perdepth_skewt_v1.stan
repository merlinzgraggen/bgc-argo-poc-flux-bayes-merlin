// perdepth_skewt_v1.stan
// One depth, no profile effect.  ln F ~ Jones-Faddy skew-t(x beta, exp(x gamma), a, b).
// Same model as alldepth_skewt_v1.stan, with corrected comments on a and b.
// Tails: the RIGHT tail falls like z^-(2b+1), the LEFT like |z|^-(2a+1), z = (y - mu) / sigma.
// a = b: symmetric Student-t with nu = 2a.  a, b -> infinity: Normal.  a > b: heavier right tail.
// x beta is the location, exp(x gamma) the scale; neither is the mean, median or SD when a != b.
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
  real<lower=0.5> a;   // left tail
  real<lower=0.5> b;   // right tail
}
model {
  beta ~ normal(0, 5);
  gamma ~ normal(0, 2);
  a ~ gamma(2, 0.1);   // mean 20: from very heavy tails (0.5) to nearly Normal (50+)
  b ~ gamma(2, 0.1);
  y ~ jf_skew_t(x * beta, exp(x * gamma), a, b);
}
