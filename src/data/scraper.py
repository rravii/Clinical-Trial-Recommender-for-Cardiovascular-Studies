import requests
import pandas as pd
import time
import os
import sys

# Get the absolute path of the 'heartmatch_recommender' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Add it to Python's path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import RAW_DIR, ensure_data_directories

def fetch_trials_from_api(max_pages=3):
    """Fetches clinical trial data from the API handling pagination."""
    url = "https://clinicaltrials.gov/api/v2/studies"
    all_raw_trials = []
    page_token = None
    
    print("Initiating API connection...")
    
    for page in range(max_pages):
        print(f"-> Fetching page {page + 1}...")
        
        params = {
            "format": "json",
            "query.cond": "Cardiovascular Diseases",
            "filter.overallStatus": "RECRUITING",
            "fields": "NCTId,BriefTitle,BriefSummary,Condition,InterventionName,EligibilityCriteria,MinimumAge,MaximumAge,Sex,Phase,LeadSponsorName,LocationCity,LocationCountry",
            "pageSize": 1000
        }
        
        if page_token:
            params["pageToken"] = page_token
            
        response = requests.get(url, params=params)
        
        if response.status_code == 200:
            data = response.json()
            if 'studies' in data:
                all_raw_trials.extend(data['studies'])
            
            page_token = data.get('nextPageToken')
            if not page_token:
                print("End of dataset reached.")
                break
            time.sleep(1)
        else:
            print(f"API Error: Received status code {response.status_code}")
            break
            
    print(f"Successfully downloaded {len(all_raw_trials)} raw trial records.")
    return all_raw_trials

def flatten_trial_data(raw_data):
    """Takes raw nested JSON and flattens it into a 2D format."""
    processed_list = []
    
    for trial in raw_data:
        if not isinstance(trial, dict):
            continue
            
        protocol = trial.get('protocolSection', {})
        id_mod = protocol.get('identificationModule', {})
        desc_mod = protocol.get('descriptionModule', {})
        eligibility = protocol.get('eligibilityModule', {})
        
        conditions_list = protocol.get('conditionsModule', {}).get('conditions', [])
        interventions_list = protocol.get('armsInterventionsModule', {}).get('interventions', [])
        intervention_names = [inv.get('name', '') for inv in interventions_list if inv.get('name')]
        
        phases = protocol.get('designModule', {}).get('phases', [])
        locations_list = protocol.get('contactsLocationsModule', {}).get('locations', [])
        
        raw_locations = [
            f"{loc.get('city')}, {loc.get('country')}" 
            for loc in locations_list if loc.get('city') or loc.get('country')
        ]
            
        processed_list.append({
            'NCTId': id_mod.get('nctId'),
            'Title': id_mod.get('briefTitle'),
            'Summary': desc_mod.get('briefSummary'),
            'Condition': ", ".join(conditions_list) if conditions_list else None,
            'Intervention': ", ".join(intervention_names) if intervention_names else None,
            'Criteria': eligibility.get('eligibilityCriteria'),
            'MinAge': eligibility.get('minimumAge'),
            'MaxAge': eligibility.get('maximumAge'),
            'Sex': eligibility.get('sex'),
            'Phase': phases[0] if phases else None,
            'Sponsor': protocol.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {}).get('name'),
            'Locations': " | ".join(raw_locations) if raw_locations else None
        })
        
    return pd.DataFrame(processed_list)

if __name__ == "__main__":
    ensure_data_directories()
    
    raw_json = fetch_trials_from_api(max_pages=50)
    df_trials = flatten_trial_data(raw_json)
    
    output_path = RAW_DIR / 'cardio_trials_raw_flatten.csv'
    df_trials.to_csv(output_path, index=False)
    print(f"Extraction Complete! Saved to {output_path}")