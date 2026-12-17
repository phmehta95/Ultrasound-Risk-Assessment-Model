from datetime import datetime
import pandas as pd
import bambi as bmb
import numpy as np
import arviz as az
import matplotlib.pyplot as plt




#1. Data Preparation 
#Cleaning Data from imported spreadsheet

#Load the Excel spreadsheet with scanner info 
filepath = "021126_US_BH.xlsx"
df = pd.read_excel(filepath, sheet_name="Risk")

#Timestamp to calculate todays date
today = pd.Timestamp.today().normalize() 

#List of variables from spreadsheet to include
date_cols = [
    "Last Repair Date",
    "Last PPM Date",
    "Next PPM Date",
    "Purchase Date",
    "Installation Date",
    "Battery Last Replaced",
    "Battery Last Checked",
]


#Conversion into NaT (Not A Time) so it doesn't throw an error and mess up dataframe
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")

#Create the new DataFrame containing the calculated time metrics (in days)
processed_df = pd.DataFrame()

# Identification information for scanners
processed_df["Equipment No"] = df["Equipment No"]
processed_df["Serial No"] = df["Serial No"]

################################################
###########Relevant variables###################
################################################

# Time from last repair date (Today - Last Repair Date)
processed_df["Days_Since_Last_Repair"] = (
    today - df["Last Repair Date"]
).dt.days

# Time from last PPM date (Today - Last PPM Date)
processed_df["Days_Since_Last_PPM"] = (today - df["Last PPM Date"]).dt.days

# Time until next PPM date (Next PPM Date - Today) [Negative values mean overdue]
processed_df["Days_Until_Next_PPM"] = (
    df["Next PPM Date"] - today
).dt.days

# Number of days from purchase date (Today - Purchase Date)
processed_df["Days_Since_Purchase"] = (today - df["Purchase Date"]).dt.days

# Number of days from installation date (Today - Installation Date)
processed_df["Days_Since_Installation"] = (
    today - df["Installation Date"]
).dt.days

#Number of days from Battery last replaced  (Today - Battery Last Replaced)
processed_df["Days_Since_Battery_Replaced"] = (
    today - df["Battery Last Replaced"]
).dt.days

# Number of days from Battery last checked  (Today - Battery Last Checked)
processed_df["Days_Since_Battery_Checked"] = (
    today - df["Battery Last Checked"]
).dt.days


#Support level (with strings cleaned)
processed_df["Support_Level"] = df["Support Level"].astype(str).str.strip()

#Unit price (to determine high end, middle end and low end scanners so risk can be assigned)
processed_df["Unit_Cost"] = pd.to_numeric(df["Unit Price"], errors="coerce")



#Conversion into years for years since last ppm and also age means that the priors will make more sense (won't be tiny little fractions)
processed_df["Years_Since_Last_PPM"] = (processed_df["Days_Since_Last_PPM"] / 365.25)
processed_df["Years_Since_Installation"] = processed_df["Days_Since_Installation"] / 365.25

#2. #Add definitions here which could impact risk - priors, support level definitions
#Each prior impacts the probability of nudging towards risk
#The risk probability is defined in terms of log-odds
priors = {
    "Intercept": bmb.Prior("Normal", mu=-1.0, sigma=1.5),
    # ~0.18 log-odds increase per year since scanner installation (~1.46 over 8 years)
    "Years_Since_Installation": bmb.Prior("Normal", mu=0.18, sigma=0.25),
    # ~0.75 log-odds increase per year since last PPM
    "Years_Since_Last_PPM": bmb.Prior("Normal", mu=0.75, sigma=0.50),
    # Strong prior (small sigma = 0.35)
    "Sup_InHouse_KPI": bmb.Prior("Normal", mu=0.8, sigma=0.35),
    # Medium prior (medium sigma = 0.75)
    "Sup_PPM_ExtRepairs_KPI": bmb.Prior("Normal", mu=0.8, sigma=0.75),
    # Weak prior (large sigma = 1.50 -> greater uncertainty on effect size)
    "Sup_Full_External": bmb.Prior("Normal", mu=0.8, sigma=1.50),
    "Unit_Cost": bmb.Prior("Normal", mu=0.0, sigma=0.075),
    #Neutral starting priors for mid and high end scanners - the data itself will determine the cost
    "Tier_Mid_End": bmb.Prior("Normal", mu=0.0, sigma=0.75),
    "Tier_High_End": bmb.Prior("Normal", mu=0.0, sigma=0.75),
}
###############Tier categorisation for different variables###############
#Define support levels to help produce risk flag 
low_risk_support = {
    "Full In-House Support (On KPI) <DASH>",
    "Full External Contract",
    "In-House PPM + External Repairs (On KPI) <P> <DASH>"
}
high_risk_support = {
    "Repairs/EST Only (No PPM)",
    "No Clinical Engineering Support",
}

#Tier categorisation for scanner unit price
def map_cost_tier(val):
    if pd.isna(val):
        return np.nan
    elif val <=32000:
        return "Low_End"
    elif val <=60000:
        return "Mid_End"
    else:
        return "High_End"    
    
processed_df["Scanner_Tier"] = processed_df["Unit_Cost"].apply(map_cost_tier)
processed_df["Unit_Cost"] = processed_df["Unit_Cost"] / 1000.0
#Map low and high risk support to the support levels defined above
def map_support_tier(val):
    if val in low_risk_support:
        return "Lower_Risk_Support"
    elif val in high_risk_support:
        return "Higher_Risk_Support"
    else:
        return np.nan
processed_df["Support_Tier"] = processed_df["Support_Level"].apply(map_support_tier)


# Create the three binary support indicator columns - takes Support Level column and goes through and puts 0 or 1 depending on the level of support
s = processed_df["Support_Level"]
processed_df["Sup_InHouse_KPI"] = (s == "Full In-House Support (On KPI) <DASH>").astype(int)
processed_df["Sup_PPM_ExtRepairs_KPI"] = (s == "In-House PPM + External Repairs (On KPI) <P> <DASH>").astype(int)
processed_df["Sup_Full_External"] = (s == "Full External Contract").astype(int)


## Create the three binary cost indicator columns - takes Cost Level column and goes through and puts 0 or 1 depending on the level of support
processed_df["Tier_Low_End"] = (processed_df["Scanner_Tier"] == "Low_End").astype(int) 
processed_df["Tier_Mid_End"] = (processed_df["Scanner_Tier"] == "Mid_End").astype(int)
processed_df["Tier_High_End"] = (processed_df["Scanner_Tier"] == "High_End").astype(int)

#3. Create the risk flag - strict binary (1 = QA is a priority, 0 = Stable)
processed_df["Risk_Flag"] = (
    (processed_df["Years_Since_Installation"] > 8 ) #Risk flag = 1 if number of days since installation is greater than 8 years
    | (processed_df["Years_Since_Last_PPM"] > 1) #Risk flag = 1 for greater than a year since last PPM
    |    (processed_df["Support_Tier"] == "Higher_Risk_Support") #Risk flag = 1 for Higher Risk Support Tiers
).astype(int)

# Save processed DataFrame to new Excel file
processed_df.to_excel("model_input_metrics.xlsx", index=False)


#Remove rows containing missing information
model_data = processed_df.dropna(
subset=["Years_Since_Installation", "Years_Since_Last_PPM", "Sup_InHouse_KPI", "Sup_PPM_ExtRepairs_KPI", "Sup_Full_External", "Unit_Cost", "Tier_Mid_End", "Tier_High_End", "Risk_Flag"]
)
#print(processed_df["Risk_Flag"].value_counts())


#4. Define the Bayesian Model using Bambi
model = bmb.Model(
    formula = "Risk_Flag ~ Years_Since_Installation + Years_Since_Last_PPM + Sup_InHouse_KPI + Sup_PPM_ExtRepairs_KPI + Sup_Full_External + Unit_Cost + Tier_Mid_End + Tier_High_End", 
    data = model_data,
    family = "bernoulli",
    priors=priors
)
#Specify draws (how many data points to sample), chains (how many starting points), tune (number of trial run steps) and target_accept (length of steps to take)
risk_data = model.fit(draws=2000, tune=1000, chains=4, target_accept=0.9)

#Use model to predict posterior probabilities
model.predict(risk_data, kind="response")
pred_prob = risk_data.posterior_predictive["Risk_Flag"]

#Average across number of starting points for model and sampling points to get one probability of failure for each scanner
model_data["Predicted_Risk_Probability"] = pred_prob.mean(
    dim=["chain", "draw"]
).values

# 5. Sort probability of scanner failure from high to low
prioritized_scanners = model_data.sort_values(
    by="Predicted_Risk_Probability", ascending=False
)
# 6. Save to excel file 
prioritized_scanners.to_excel("ultrasound_qa_priorities.xlsx",index=False)


#########Plots###########
#Plotting how unit price impacts probability of scanner breakdown
p = bmb.interpret.plot_predictions(
    model,
    risk_data,
    conditional="Unit_Cost",
    prob=0.94,
)


print(model)

#ax = plt.gca()
#ax.set_xlabel("unit_cost (thousands)")
#ax.set_ylabel("Posterior Predictive Probability")
#ax.set_title("unit_cost vs. Posterior Predictive Probability (94% HDI)")

#plt.tight_layout()
#plt.savefig("unit_cost_vs_posterior_prob.png", dpi=150)
#plt.show()