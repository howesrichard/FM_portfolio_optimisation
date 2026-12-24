# Conventions for this repository

- Expected returns, volatilities and the risk-free rate are decimals per year: 0.08 is 8% a year. A covariance matrix is annualised.
- Asset labels come from the table itself (`prices.columns`, `mu.index`). Never type a separate list of labels.
- Optimise with `scipy.optimize.minimize` and `method="SLSQP"`.
- If the optimiser fails, or the inputs make the problem impossible, raise an error. Never return a guess.
- The risk-free rate is always passed in as an argument. Do not give it a default value or type it inside a function.
