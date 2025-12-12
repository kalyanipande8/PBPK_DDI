import numpy as np
from scipy.integrate import odeint

class PBPKModel:
    def __init__(self, params):
        self.params = params
        # Physiological parameters (Standard Human 70kg)
        self.Qh = 1.5 * 60  # L/h (Hepatic blood flow)
        self.Vh = 1.5       # L (Liver volume)
        self.Vsys = 40.0    # L (Systemic volume - simplified)
        
    def ode_system(self, y, t, drug_params, inhibitor_conc=None):
        """
        y[0]: Amount in Gut (mg)
        y[1]: Amount in Liver (mg)
        y[2]: Amount in Central/Systemic (mg)
        """
        Agut, Aliver, Acentral = y
        
        # Drug specific parameters
        ka = drug_params['ka']
        CLint = drug_params['CLint_hep'] * 60 # Convert to L/h if needed, assuming input is L/min or similar. 
        # Let's assume input CLint is L/h for simplicity in this demo or scale it. 
        # Usually CLint is per mg protein or per kg liver. 
        # Let's assume the JSON provides effective CLint_hep in L/h for the whole liver.
        
        fup = drug_params['fup']
        BP = drug_params['BP'] # Blood to plasma ratio
        
        # Concentrations
        # C_liver = Aliver / Vliver
        Cliver = Aliver / self.Vh
        
        # C_central = Acentral / Vsys
        Ccentral = Acentral / self.Vsys
        
        # Unbound concentration in liver for metabolism
        # Assuming well-stirred model
        # Cu_liver = Cliver * fup (simplified)
        
        # DDI Effect: Competitive Inhibition
        if inhibitor_conc is not None:
            # inhibitor_conc is a function of time or a constant array passed? 
            # For simplicity, let's assume inhibitor_conc is a value passed at this time step 
            # But odeint expects a function. 
            # We will handle DDI by simulating inhibitor first, then using its concentration profile.
            
            # If inhibitor_conc is a scalar (steady state assumption) or we interpolate
            Ki = drug_params.get('Ki_interaction', 1.0) # Ki for the interaction
            I = inhibitor_conc
            CLint = CLint / (1 + I/Ki)

        # Rate of change
        # Absorption
        dAgut_dt = -ka * Agut
        
        # Liver
        # Inflow from Gut: ka * Agut
        # Inflow from Systemic: Qh * Ccentral * BP (Blood concentration entering)
        # Outflow to Systemic: Qh * Cliver * BP
        # Metabolism: - CLint * Cliver_unbound 
        # Note: Well-stirred model usually uses blood clearance. 
        # CL_hep = (Qh * fup * CLint) / (Qh + fup * CLint / BP)
        # Rate of elimination = CL_hep * C_inlet? No, let's stick to mass balance.
        
        # Mass balance approach:
        # Rate in = ka*Agut + Qh * Ccentral
        # Rate out = Qh * Cliver + Rate_metabolism
        # Rate_metabolism = CLint * Cliver * fup
        
        dAliver_dt = ka * Agut + self.Qh * Ccentral - self.Qh * Cliver - CLint * Cliver * fup
        
        # Central
        # Inflow from Liver: Qh * Cliver
        # Outflow to Liver: Qh * Ccentral
        # Renal elimination could be added here: - CLrenal * Ccentral
        
        dAcentral_dt = self.Qh * Cliver - self.Qh * Ccentral
        
        return [dAgut_dt, dAliver_dt, dAcentral_dt]

    def simulate(self, t_span, drug_name, dose, inhibitor_profile=None, interaction_params=None):
        """
        Simulate the concentration-time profile.
        inhibitor_profile: function I(t) that returns inhibitor concentration at liver at time t
        """
        drug_params = self.params[drug_name]
        if interaction_params:
            drug_params['Ki_interaction'] = interaction_params['Ki']
            
        y0 = [dose, 0.0, 0.0] # Initial conditions
        
        if inhibitor_profile:
            # We need to define a wrapper for odeint that calls inhibitor_profile(t)
            def model_func(y, t):
                I = inhibitor_profile(t)
                return self.ode_system(y, t, drug_params, inhibitor_conc=I)
            
            sol = odeint(model_func, y0, t_span)
        else:
            def model_func(y, t):
                return self.ode_system(y, t, drug_params)
            
            sol = odeint(model_func, y0, t_span)
            
        return sol

