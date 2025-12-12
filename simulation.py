import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from scipy.interpolate import interp1d
from model import PBPKModel

def run_simulation():
    # Load parameters
    with open('../data/drug_parameters.json', 'r') as f:
        params = json.load(f)
        
    model = PBPKModel(params)
    
    # Time span for simulation (0 to 24 hours)
    t_span = np.linspace(0, 24, 1000)
    
    # 1. Simulate Inhibitor (Ketoconazole)
    print("Simulating Inhibitor (Ketoconazole)...")
    keto_dose = params['Ketoconazole']['dose']
    sol_keto = model.simulate(t_span, 'Ketoconazole', keto_dose)
    
    # Calculate Liver Concentration of Inhibitor over time
    # Cliver = Aliver / Vliver
    Aliver_keto = sol_keto[:, 1]
    Cliver_keto = Aliver_keto / model.Vh
    
    # Create an interpolation function for Inhibitor concentration
    # This will be used as I(t) in the substrate simulation
    I_func = interp1d(t_span, Cliver_keto, kind='cubic', fill_value="extrapolate")
    
    # 2. Simulate Substrate (Midazolam) - Control (No Inhibitor)
    print("Simulating Substrate (Midazolam) - Control...")
    midz_dose = params['Midazolam']['dose']
    sol_midz_control = model.simulate(t_span, 'Midazolam', midz_dose)
    Csys_midz_control = sol_midz_control[:, 2] / model.Vsys
    
    # 3. Simulate Substrate (Midazolam) - DDI (With Inhibitor)
    print("Simulating Substrate (Midazolam) - DDI...")
    # We need the Ki of Ketoconazole on Midazolam. 
    # In a real scenario, this comes from in vitro data.
    # Let's use the Ki from Ketoconazole params for this interaction.
    interaction_params = {'Ki': params['Ketoconazole']['Ki']}
    
    sol_midz_ddi = model.simulate(t_span, 'Midazolam', midz_dose, 
                                  inhibitor_profile=I_func, 
                                  interaction_params=interaction_params)
    Csys_midz_ddi = sol_midz_ddi[:, 2] / model.Vsys
    
    # 4. Analysis
    auc_control = np.trapz(Csys_midz_control, t_span)
    auc_ddi = np.trapz(Csys_midz_ddi, t_span)
    aucr = auc_ddi / auc_control
    
    print(f"\n--- Results ---")
    print(f"AUC Control: {auc_control:.2f} mg*h/L")
    print(f"AUC DDI: {auc_ddi:.2f} mg*h/L")
    print(f"AUC Ratio (AUCR): {aucr:.2f}")
    
    if aucr > 5:
        print("Interpretation: Strong Inhibition")
    elif aucr > 2:
        print("Interpretation: Moderate Inhibition")
    elif aucr > 1.25:
        print("Interpretation: Weak Inhibition")
    else:
        print("Interpretation: No Significant Interaction")

    # 5. Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(t_span, Csys_midz_control, label='Midazolam Alone', linewidth=2)
    plt.plot(t_span, Csys_midz_ddi, label='Midazolam + Ketoconazole', linewidth=2, linestyle='--')
    plt.title('PBPK Simulation: Midazolam-Ketoconazole Interaction')
    plt.xlabel('Time (h)')
    plt.ylabel('Systemic Concentration (mg/L)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('../notebooks/ddi_simulation_plot.png')
    print("\nPlot saved to ../notebooks/ddi_simulation_plot.png")

if __name__ == "__main__":
    run_simulation()
