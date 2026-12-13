
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import curve_fit



ALPHA_TRUE = -1.3 #Jones et al values
LOGMSTAR_TRUE = 9.9
PHISTAR_TRUE = 4.8e-3

LOGM_MIN = 7.0
LOGM_MAX = 11.0

F_SKY = 0.1
D_MIN = 1.0
D_SURVEY = 100.0

S_LIM = 0.5
BIN_WIDTH = 0.2

# Solid angle covered by the survey, in steradians
OMEGA = F_SKY * 4.0 * np.pi

# Total survey volume
V_SURVEY = (OMEGA / 3.0) * (
    D_SURVEY**3 - D_MIN**3
)

# Conversion constant for HI mass
HI_CONSTANT = 2.356e5


#Defining the schechter function

def schechter_logphi(
    logM,
    alpha=ALPHA_TRUE,
    logMstar=LOGMSTAR_TRUE,
    phistar=PHISTAR_TRUE
):
    """
    Schechter HIMF per dex.
    Input: log10(HI mass).
    Output: number density per dex.
    """

    # Convert log mass into linear mass ratio
    x = 10.0**(logM - logMstar)

    # Schechter function per logarithmic mass interval
    phi = (
        np.log(10.0)
        * phistar
        * x**(alpha + 1.0)
        * np.exp(-x)
    )

    return phi


#Maximum accessible volume determination

def vmax(M):
    """
    Calculate the maximum volume in which a galaxy
    of HI mass M can be detected.
    """

    # Maximum detectable distance from the flux limit
    D_max = np.sqrt(M / (HI_CONSTANT * S_LIM))

    # A galaxy cannot be detected beyond the survey boundary
    D_max = np.minimum(D_max, D_SURVEY)

    # Accessible volume, accounting for the inner cutoff
    volume = (OMEGA / 3.0) * (
        D_max**3 - D_MIN**3
    )

    # If D_max is below D_MIN, accessible volume is zero
    return np.maximum(volume, 0.0)



print("\nCHECKPOINT A")

for mass in [1e7, 1e9, 1e10]:

    D_max = np.sqrt(mass / (HI_CONSTANT * S_LIM))
    volume = vmax(mass)

    print(
        f"M = {mass:.1e} Msun | "
        f"Dmax = {D_max:.2f} Mpc | "
        f"Vmax = {volume:.2f} Mpc^3"
    )

print(f"Survey volume = {V_SURVEY:.2f} Mpc^3")


#Fake catalogue

def generate_catalogue(seed=42):

    # Reproducible random number generator
    rng = np.random.default_rng(seed)

    # Fine grid in log mass
    logM_grid = np.arange(
        LOGM_MIN,
        LOGM_MAX + 0.0005,
        0.001
    )

    # Evaluate the true Schechter function
    phi_grid = schechter_logphi(logM_grid)

    # Expected number of galaxies in the full survey
    integral = trapezoid(phi_grid, logM_grid)

    N_expected = V_SURVEY * integral

    # Draw actual galaxy count using Poisson statistics
    N_galaxies = rng.poisson(N_expected)

    # Build the cumulative probability distribution
    cdf = cumulative_trapezoid(
        phi_grid,
        logM_grid,
        initial=0.0
    )

    # Normalise the CDF so that its final value is 1
    cdf = cdf / cdf[-1]

    # Draw random probabilities
    random_values = rng.random(N_galaxies)

    # Convert probabilities into galaxy masses
    logM = np.interp(
        random_values,
        cdf,
        logM_grid
    )

    # Convert log masses into linear masses
    M = 10.0**logM

    # Draw galaxy distances uniformly in volume
    u = rng.random(N_galaxies)

    D = (
        D_MIN**3
        + u * (D_SURVEY**3 - D_MIN**3)
    )**(1.0 / 3.0)

    # Calculate integrated HI flux
    flux = M / (HI_CONSTANT * D**2)

    # Apply the survey detection limit
    detected = flux >= S_LIM

    # Keep only detected galaxies
    detected_logM = logM[detected]
    detected_M = M[detected]

    print("\nCHECKPOINT B")
    print(f"Expected galaxies = {N_expected:.0f}")
    print(f"Generated galaxies = {N_galaxies}")
    print(f"Detected galaxies = {len(detected_M)}")

    return detected_logM, detected_M

#Estimating HIMF

def estimate_himf(logM_detected, M_detected):

    # Create bins of width 0.2 dex
    bins = np.arange(
        LOGM_MIN,
        LOGM_MAX + BIN_WIDTH / 2,
        BIN_WIDTH
    )

    # Calculate 1/Vmax for each detected galaxy
    volumes = vmax(M_detected)

    # Safety check: do not divide by zero
    valid = volumes > 0

    logM_detected = logM_detected[valid]
    volumes = volumes[valid]

    weights = 1.0 / volumes

    # Sum of weights in each mass bin
    sum_weights, _ = np.histogram(
        logM_detected,
        bins=bins,
        weights=weights
    )

    # Sum of squared weights for uncertainty
    sum_weights_squared, _ = np.histogram(
        logM_detected,
        bins=bins,
        weights=weights**2
    )

    # Number of detected galaxies in each bin
    counts, _ = np.histogram(
        logM_detected,
        bins=bins
    )

    # Divide by bin width to get density per dex
    phi = sum_weights / BIN_WIDTH

    # Poisson uncertainty
    error = np.sqrt(sum_weights_squared) / BIN_WIDTH

    # Bin centres
    centres = (bins[:-1] + bins[1:]) / 2.0

    # Keep bins containing at least 3 detections
    keep = (
        (counts >= 3)
        & (phi > 0)
        & (error > 0)
    )

    return centres, phi, error, counts, keep

#Fitting the schechter function

def fit_himf(centres, phi, error, keep):

    # Select bins that passed our detection-count cut
    x = centres[keep]
    y = phi[keep]
    sigma = error[keep]

    # Convert density and its error into log space
    log_y = np.log10(y)

    sigma_log = sigma / (y * np.log(10.0))

    # Model to fit: parameters are alpha, logMstar, log10(phistar)
    def log_model(logM, alpha, logMstar, log10_phistar):

        phistar = 10.0**log10_phistar

        return np.log10(
            schechter_logphi(
                logM,
                alpha,
                logMstar,
                phistar
            )
        )

    # Initial parameter guesses
    initial_guess = [-1.2, 9.8, np.log10(4.8e-3)]

    # Restrict parameters to physically sensible ranges
    lower_bounds = [-2.5, 8.0, -5.0]
    upper_bounds = [-0.3, 11.0, 0.0]

    # Perform weighted least-squares fitting
    parameters, covariance = curve_fit(
        log_model,
        x,
        log_y,
        p0=initial_guess,
        sigma=sigma_log,
        absolute_sigma=True,
        bounds=(lower_bounds, upper_bounds),
        maxfev=20000
    )

    # Parameter uncertainties from covariance matrix
    parameter_errors = np.sqrt(np.diag(covariance))

    return parameters, parameter_errors




def run_one_mock(seed=42):

    # Generate fake observations
    logM_detected, M_detected = generate_catalogue(seed)

    # Estimate the HIMF
    centres, phi, error, counts, keep = estimate_himf(
        logM_detected,
        M_detected
    )

    # Fit the estimated HIMF
    parameters, parameter_errors = fit_himf(
        centres, phi, error, keep
    )

    alpha_fit, logMstar_fit, log10_phistar_fit = parameters

    # True curve at the bin centres
    true_phi = schechter_logphi(centres)

    # Calculate chi-square against the true curve
    chi2 = np.sum(
        (
            (np.log10(phi[keep]) - np.log10(true_phi[keep]))
            / (error[keep] / (phi[keep] * np.log(10.0)))
        )**2
    )

    dof = np.sum(keep)

    print("\nCHECKPOINT C")
    print(f"Alpha = {alpha_fit:.4f} +/- {parameter_errors[0]:.4f}")
    print(f"log Mstar = {logMstar_fit:.4f} +/- {parameter_errors[1]:.4f}")
    print(f"log10(phistar) = {log10_phistar_fit:.4f} +/- {parameter_errors[2]:.4f}")
    print(f"Chi-square / dof = {chi2:.2f} / {dof}")

    # Fitted curve
    fitted_phi = 10.0**(
        np.log10(schechter_logphi(
            centres,
            alpha_fit,
            logMstar_fit,
            10.0**log10_phistar_fit
        ))
    )

    # Plot
    plt.figure(figsize=(9, 6))

    plt.errorbar(
        centres[keep],
        phi[keep],
        yerr=error[keep],
        fmt="o",
        capsize=3,
        label="Recovered HIMF"
    )

    plt.plot(
        centres,
        true_phi,
        label="True Schechter function"
    )

    plt.plot(
        centres,
        fitted_phi,
        "--",
        label="Fitted Schechter function"
    )

    plt.yscale("log")
    plt.xlabel(r"$\log_{10}(M_{\rm HI}/M_\odot)$")
    plt.ylabel(r"$\phi$ (Mpc$^{-3}$ dex$^{-1}$)")
    plt.title("Mock H I Mass Function")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("himf_mock.png", dpi=200)
    plt.show()

    return parameters, parameter_errors



def repeat_mocks(number=100):

    results = []
    uncertainties = []

    for seed in range(number):

        try:
            logM_detected, M_detected = generate_catalogue(seed)

            centres, phi, error, counts, keep = estimate_himf(
                logM_detected, M_detected
            )

            parameters, parameter_errors = fit_himf(
                centres, phi, error, keep
            )

            results.append(parameters)
            uncertainties.append(parameter_errors)

        except (ValueError, RuntimeError, FloatingPointError):
            print(f"Fit failed for seed {seed}")

    results = np.array(results)
    uncertainties = np.array(uncertainties)

    # True parameter values in the same order as the fit
    true_parameters = np.array([
        ALPHA_TRUE,
        LOGMSTAR_TRUE,
        np.log10(PHISTAR_TRUE)
    ])

    # Calculate pulls
    pulls = (results - true_parameters) / uncertainties

    print("\n100-MOCK RESULTS")
    print(f"Successful fits: {len(results)} / {number}")

    names = ["Alpha", "log Mstar", "log10(phistar)"]

    for i, name in enumerate(names):

        print(
            f"{name}: "
            f"mean pull = {np.mean(pulls[:, i]):.3f}, "
            f"pull spread = {np.std(pulls[:, i], ddof=1):.3f}"
        )

    # Save fitted parameters and their uncertainties
    np.savetxt(
        "himf_mock_results.csv",
        np.column_stack((results, uncertainties)),
        delimiter=",",
        header="alpha,logMstar,log10phistar,err_alpha,err_logMstar,err_log10phistar",
        comments=""
    )




if __name__ == "__main__":

    # First test one mock
    run_one_mock(seed=42)

    # Then test 100 independent mocks
    repeat_mocks(number=100)

