import hmac
from datetime import datetime, timezone
from io import BytesIO
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import streamlit as st
import pydeck as pdk

st.set_page_config(page_title="CCD | Admin V4.4.2", page_icon="📍", layout="wide", initial_sidebar_state="collapsed")
st.markdown('''<style>.block-container{padding-top:1rem;max-width:1450px}h1,h2,h3{color:#084a82}div[data-testid="stMetric"]{border:1px solid #dce6ef;border-radius:12px;padding:12px;background:#f8fbff}div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:12px} .stButton>button[kind="primary"]{background:#00815d;border:0}@media(max-width:700px){.block-container{padding:0.7rem}.stDataFrame{font-size:12px}}</style>''', unsafe_allow_html=True)
st.title("CUSTOMER CARE DAY")
st.caption("WE CARE. YOU DRIVE. | Admin Dashboard V4.4.2 | Pakistan Standard Time (PKT)")

required = ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "ADMIN_PASSWORD"]
missing = [key for key in required if not st.secrets.get(key)]
if missing:
    st.error("Missing Streamlit Secrets: " + ", ".join(missing))
    st.stop()
if not st.session_state.get("admin_ok", False):
    with st.form("login"):
        password = st.text_input("Administrator password", type="password")
        login = st.form_submit_button("Sign in", type="primary")
    if login:
        if hmac.compare_digest(password, str(st.secrets["ADMIN_PASSWORD"])):
            st.session_state.admin_ok = True
            st.rerun()
        st.error("Incorrect password")
    st.stop()

BASE = str(st.secrets["SUPABASE_URL"]).rstrip("/")
KEY = str(st.secrets["SUPABASE_SERVICE_ROLE_KEY"])
if not BASE.startswith("https://") or not BASE.endswith(".supabase.co"):
    st.error("SUPABASE_URL must be the project URL ending in .supabase.co")
    st.stop()

with st.sidebar:
    st.success("Administrator signed in")
    if st.button("Sign out", use_container_width=True):
        st.session_state.admin_ok = False
        st.rerun()
    if st.button("Refresh from Supabase", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Phase 6: isolated test administration, server-only service role.
def competition_rpc(name, payload):
    r = requests.post(f"{BASE}/rest/v1/rpc/{name}", json=payload, headers={"apikey":KEY,"Authorization":f"Bearer {KEY}"}, timeout=30)
    if not r.ok:
        try: message = r.json().get("message", "Request rejected")
        except ValueError: message = "Request rejected"
        raise RuntimeError(f"HTTP {r.status_code}: {message}")
    return r.json() if r.content else None

import json, base64, re, time, random

def validate_ai_draft(value, image=False):
    def nonempty(v): return isinstance(v,str) and bool(v.strip())
    if not image:
        if not isinstance(value,dict) or not all(nonempty(value.get(k)) for k in ('title','prompt')):
            raise ValueError('Invalid question structure')
        opts=value.get('options')
        if not isinstance(opts,list) or len(opts)!=6 or not all(nonempty(v) for v in opts) or len({v.strip().casefold() for v in opts})!=6 or value.get('marks')!=[100,80,60,40,20,0]:
            raise ValueError('Invalid options or marks')
    else:
        categories={'Mechanical','Electrical','Fire and explosion','Trip / fall','Housekeeping','Emergency access','Environmental','Other'}
        if not isinstance(value,list) or len(value)>10: raise ValueError('Invalid hazard list')
        for h in value:
            if not isinstance(h,list) or len(h)!=7 or not all(type(v) in (int,float) for v in h[:4]) or not (0<=h[0]<h[2]<=1 and 0<=h[1]<h[3]<=1) or not all(nonempty(v) for v in h[4:]) or h[5] not in categories:
                raise ValueError('Invalid hazard coordinates or category')
    return value

class GeminiUnavailable(ValueError):
    """Recoverable Gemini service issue; no saved content is rolled back."""

def gemini_models(force=False):
    key=str(st.secrets.get('GEMINI_API_KEY','')).strip()
    if not key: raise ValueError('Add GEMINI_API_KEY to Streamlit Secrets first, or import the ready-made bank.')
    cache=st.session_state.get('ccd_model_cache')
    if not force and cache and time.monotonic()-cache[0]<900:
        return cache[1]
    base='https://generativelanguage.googleapis.com/v1beta/models'
    headers={'x-goog-api-key':key}
    models=[]; token=None
    try:
        for _ in range(5):
            params={'pageSize':100}
            if token: params['pageToken']=token
            r=requests.get(base,headers=headers,params=params,timeout=(8,20))
            if r.status_code in (401,403): raise ValueError('Gemini authorization failed. Check Streamlit Secrets and permissions.')
            if not r.ok: raise GeminiUnavailable(f'Model discovery unavailable (HTTP {r.status_code}).')
            page=r.json()
            for m in page.get('models',[]):
                name=m.get('name','').removeprefix('models/')
                if re.fullmatch(r'gemini-[A-Za-z0-9._-]+',name) and 'generateContent' in m.get('supportedGenerationMethods',[]) and not any(x in name.lower() for x in ('embedding','image','tts','audio','live','robotics','computer-use','deep-research')):
                    models.append(name)
            token=page.get('nextPageToken')
            if not token: break
    except requests.RequestException:
        raise GeminiUnavailable('Gemini model discovery could not connect.') from None
    preferred=str(st.secrets.get('GEMINI_MODEL','')).removeprefix('models/')
    def rank(name):
        version=re.match(r'gemini-(\d+)(?:\.(\d+))?',name)
        v=tuple(int(x or 0) for x in version.groups()) if version else (0,0)
        stable=not any(x in name for x in ('preview','exp'))
        return (name==preferred, stable, 'flash' in name, 'lite' in name, v)
    models=sorted(set(models),key=rank,reverse=True)
    if not models: raise GeminiUnavailable('No compatible Gemini generation models discovered.')
    st.session_state['ccd_model_cache']=(time.monotonic(),models)
    return models

def gemini_draft(prompt, image=None, batch=False, sizes=None, deadline=None, validator=None):
    key=str(st.secrets.get('GEMINI_API_KEY','')).strip()
    models=gemini_models()
    base='https://generativelanguage.googleapis.com/v1beta/models'
    headers={'x-goog-api-key':key}
    deadline=deadline or (time.monotonic()+240)
    last=st.session_state.get('gemini_last_model')
    if last in models:
        models=[last]+[m for m in models if m!=last]
    cooldown=st.session_state.setdefault('ccd_model_cooldown',{})
    sizes=list(dict.fromkeys(sizes or ([5,3,1] if batch else [1])))
    failures=[]; tries=0; used=set()
    # Allow another model at each smaller size; stop after bounded attempts.
    for n in sizes:
        for _ in range(3 if n==sizes[-1] else 1):
            remaining=deadline-time.monotonic()
            if remaining<12 or tries>=5: break
            available=[m for m in models if cooldown.get(m,0)<=time.monotonic()]
            fresh=[m for m in available if m not in used]
            if not available:
                wait=min((cooldown.get(m,0)-time.monotonic() for m in models),default=999)
                if 0<wait<=15 and remaining>wait+15:
                    time.sleep(wait+.1)
                    available=[m for m in models if cooldown.get(m,0)<=time.monotonic()]
                    fresh=[m for m in available if m not in used]
                if not available: break
            # Prefer untried models, then retry an eligible model with smaller input.
            model=(fresh or available)[0]
            used.add(model); tries+=1
            request_prompt=prompt(n) if callable(prompt) else prompt
            parts=[{'text':request_prompt}]
            if image: parts.append({'inline_data':{'mime_type':'image/jpeg','data':image.split(',',1)[1]}})
            try:
                r=requests.post(f'{base}/{model}:generateContent',headers=headers,
                    json={'contents':[{'parts':parts}],'generationConfig':{'responseMimeType':'application/json'}},
                    timeout=(8,min(75,max(5,remaining-8))))
                if r.status_code in (401,403):
                    raise ValueError('Gemini authorization failed. Check API key and permissions.')
                if not r.ok:
                    failures.append(f'{model}: HTTP {r.status_code}')
                    if r.status_code==429:
                        try: delay=float(r.headers.get('Retry-After',60))
                        except (ValueError,TypeError): delay=60
                        cooldown[model]=time.monotonic()+max(60,min(900,delay))
                    elif r.status_code in (500,502,503,504):
                        cooldown[model]=time.monotonic()+min(30,3*2**tries)
                    elif r.status_code in (400,404):
                        cooldown[model]=time.monotonic()+120
                else:
                    try:
                        candidate=r.json()['candidates'][0]
                        if candidate.get('finishReason','STOP')!='STOP': raise ValueError('Incomplete response')
                        value=json.loads(''.join(p.get('text','') for p in candidate['content']['parts'] if not p.get('thought')))
                        if batch:
                            if not isinstance(value,list) or not 1<=len(value)<=n: raise ValueError('Invalid batch')
                            for item in value: validate_ai_draft(item)
                        elif validator is not None: validator(value)
                        else: validate_ai_draft(value,bool(image))
                    except (ValueError,KeyError,IndexError,TypeError,AttributeError):
                        failures.append(model+': incomplete/invalid JSON')
                    else:
                        st.session_state['gemini_last_model']=model
                        return value
            except requests.RequestException:
                failures.append(model+': connection/timeout')
                cooldown[model]=time.monotonic()+8
            if deadline-time.monotonic()>15:
                time.sleep(min(8,2**(tries-1))+random.uniform(0,.4))
    detail='; '.join(failures) or 'All compatible models are cooling down.'
    raise GeminiUnavailable('AI temporarily unavailable. Saved questions are safe. Resume later or import the ready-made bank. '+detail)

TOPICS = [('Customer service and attendant behaviour',20),('Public washrooms',10),('PSO Fleet Cards',10),('PSO DigiCash Cards',10),('PSO lubricants',10),('Old printed lubricant price versus revised authorized price',10),('Bank card and digital payment disputes',10),('Queue management',10),('Prohibited loose plastic fuel containers',10),('Wrong fuel dispensing',10),('Suspected water contamination',10),('Fuel theft and short dispensing complaints',10),('Short cash change',10),('Shop Stop complaints',10),('Tyre shop and car wash',10),('Quick oil change',10),('Dealer operational complaints',15),('Outlet staff workplace issues',15)]
# The agreed distribution totals 200.
HAZARD_PROMPT = 'Identify only clearly visible hazards in this photograph. Return JSON array of rows [xmin,ymin,xmax,ymax,description,category,corrective action], normalized coordinates 0 to 1 from top left. Categories: Mechanical, Electrical, Fire and explosion, Trip / fall, Housekeeping, Emergency access, Environmental, Other. No hidden hazards. Maximum 10 rows.'

def jpeg_data(raw):
    from PIL import Image, ImageOps
    im=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert('RGB'); im.thumbnail((1280,1280))
    b=BytesIO(); im.save(b,format='JPEG',quality=82)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def save_question_batch(items, approve=False):
    for item in items: validate_ai_draft(item)
    return competition_rpc('ccd_admin_questions_batch_v431',{'p_items':items,'p_approve':approve})

# Built-in curated TEST question bank (no file upload or Gemini call).
# Keep the administrator repository private if question answers must be confidential.
def ready_made_bank():
    return json.loads('[{"title":"Language gap","prompt":"A motorcyclist speaks Sindhi and seems upset that the attendant misunderstood his requested amount. The queue grows. What will you do?","options":["Ask a colleague to translate and verify the requested and dispensed amounts before agreeing a resolution","Use simple words and the dispenser display to clarify while keeping the customer informed","Refer the customer to the supervisor with the receipt","Finish the waiting transactions before discussing the complaint","Assume the customer meant the usual amount and explain that assumption","Dismiss the complaint because the customer cannot explain it in English"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"VIP priority","prompt":"A regular influential customer expects to jump a queue of several riders during rush hour. What will you do?","options":["Explain the queue fairly and offer an available alternative bay without displacing others","Ask the supervisor to help arrange equal service","Serve in sequence and apologize for waiting","Ask waiting riders if they will voluntarily allow priority","Give the regular customer precedence to retain business","Tell others that influential customers are entitled to priority"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Attendant tone","prompt":"An attendant raises his voice after a customer repeatedly asks whether the dispenser was reset. What will you do?","options":["Intervene calmly, verify the display and counsel the attendant privately after service","Have another attendant serve while you acknowledge the complaint","Apologize and refer the dispute to the shift supervisor","Ask both parties to lower their voices and continue service","Defend the attendant before checking the facts","Ask the customer to leave simply for questioning the transaction"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Accessibility","prompt":"An older driver with limited mobility cannot reach the payment counter during a busy period. What will you do?","options":["Arrange safe assistance within authorized payment controls and protect the customer\'s privacy","Ask the cashier to explain a permitted accessible payment option","Direct the driver to the least crowded safe bay and seek assistance","Ask a companion to handle payment if available","Insist that the customer use the normal counter without offering assistance","Ask someone in the queue to handle the customer\'s card and PIN"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Receipt refusal","prompt":"A customer needs a receipt for reimbursement but the printer has stopped working. What will you do?","options":["Explain the failure and arrange a verified approved alternative receipt or documented follow-up","Record the transaction reference and ask the supervisor to resolve the print issue","Try another authorized receipt terminal if available","Give the customer contact details to request a receipt later","Suggest the customer use a bank SMS instead without checking reimbursement needs","Invent a receipt with an unverified transaction amount"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Social media claim","prompt":"A customer begins filming, alleging your team cheated him; nearby customers can hear the exchange. What will you do?","options":["Move discussion to a safe location if agreed, preserve evidence and offer a clear escalation route","Acknowledge the concern publicly without sharing personal details and request supervisor help","Provide complaint contact details and protect the transaction record","Ask the customer to stop filming before offering further assistance","Debate the allegations in front of the crowd","Threaten to seize the phone"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Privacy at counter","prompt":"A driver complains that his vehicle registration and transaction details were announced loudly at the counter. What will you do?","options":["Apologize, minimize further disclosure and brief staff on discreet verification","Offer to complete the discussion privately with the supervisor","Stop announcing details and continue verification quietly","Explain why staff usually call out transaction information","Tell the customer no one is likely to remember the details","Repeat the details loudly to prove the record is accurate"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Rain service","prompt":"Heavy rain causes long waits; a customer expects the attendant to bring a receipt outside the protected service area. What will you do?","options":["Offer an alternative safe receipt handover and explain the delay","Ask a colleague in a safe position to assist while serving the queue","Hold the receipt at the counter and communicate availability","Ask the driver to wait until rain eases","Promise immediate delivery regardless of conditions","Pressure an attendant to disregard site safety controls"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Complaint ownership","prompt":"A visitor reports the same service complaint at two visits and says each shift blamed the other. What will you do?","options":["Open or retrieve a complaint record, take ownership and arrange a documented follow-up","Escalate the recurring issue and give the customer a reference","Listen and ask the previous shift to clarify the incident","Give the contact of a supervisor who can investigate","Offer another apology without tracking the repeated issue","Tell the customer to return when the earlier shift is on duty"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Peak service conflict","prompt":"A car driver asks for windshield cleaning while a long queue needs fueling. What will you do?","options":["Explain the wait and arrange the service at a suitable designated place if available","Ask the driver if an attendant can help after the queue clears","Prioritize safe fueling and offer an alternative time","Provide cleaning only when the next customer agrees to wait","Ignore the request without communicating","Let the vehicle remain in a busy fueling lane indefinitely"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer insult","prompt":"A customer makes a personal insult toward a trainee attendant after a billing misunderstanding. What will you do?","options":["Protect the trainee, calmly set respectful boundaries and verify the billing dispute","Have the supervisor take over while the trainee steps away","Acknowledge the customer\'s frustration and request a civil discussion","Ask the trainee to apologize before reviewing the transaction","Ignore the insult to avoid confrontation","Encourage the attendant to retaliate verbally"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Hearing difficulty","prompt":"A customer appears unable to hear the fueling confirmation and gives ambiguous hand signals. What will you do?","options":["Use clear visual or written confirmation of fuel and amount before starting","Find a colleague who can communicate more effectively","Ask the customer to point to the product and amount on display","Ask a passenger to interpret if the customer agrees","Infer the amount from a gesture and proceed","Treat the customer\'s disability as refusal to cooperate"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Delayed air service","prompt":"A customer who bought fuel complains that the air service is unavailable and says the outlet advertised it. What will you do?","options":["Verify the service status, explain honestly and offer an available approved alternative","Notify the supervisor and provide a realistic update on restoration","Apologize and share the appropriate complaint contact","Suggest another visit without confirming availability","Claim the air facility is not part of customer service","Promise a repair time without checking"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Disputed promotional claim","prompt":"A customer says a forwarded WhatsApp message promised a benefit not displayed at the outlet. What will you do?","options":["Verify the promotion with an authorized source and explain eligibility respectfully","Refer the message to management and avoid promising a benefit","Provide the customer with official information channels","State that promotions sometimes expire without verifying this one","Assume all forwarded offers are fake","Grant an unauthorized benefit just to end the discussion"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Staff uniform complaint","prompt":"A customer says an attendant\'s dirty uniform gives an impression of poor hygiene; the employee has just handled a spill response. What will you do?","options":["Acknowledge the impression, arrange appropriate replacement clothing and check staff welfare","Arrange another attendant while the supervisor assesses the situation","Explain the operational context without embarrassing the employee","Ask the employee to tidy up after the current rush","Dismiss the feedback as cosmetic","Publicly humiliate the employee in front of the customer"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Lost property","prompt":"A customer says a wallet was left at the counter; another person claims it is theirs. What will you do?","options":["Secure the item, verify ownership discreetly and log handover through authorized procedure","Ask the supervisor to handle the claim and document details","Keep the wallet securely while asking for proof of ownership","Tell both people to return later without taking their contact details","Give it to whoever first describes the wallet\'s color","Allow claimants to examine its private contents"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Refusal of service","prompt":"A customer claims another attendant refused to serve him unfairly but the reason is unclear. What will you do?","options":["Listen to both parties, establish whether a valid safety or operational restriction applies and offer a fair solution","Request supervisor review and keep the customer informed","Offer another eligible bay while the complaint is investigated","Apologize for inconvenience without checking the refusal","Automatically support the attendant\'s decision","Assume the customer caused trouble and refuse again"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Overlapping requests","prompt":"A driver asks for directions, a receipt and diesel price clarification while the attendant is serving a vehicle. What will you do?","options":["Prioritize the active transaction safely and arrange another staff member to answer the waiting driver","Acknowledge the driver and give a brief realistic wait estimate","Direct the driver to the appropriate counter after the transaction","Try to answer while maintaining attention on the ongoing service","Ignore the driver until he gives up","Interrupt the active fueling transaction to discuss directions"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Complaint escalation","prompt":"A customer requests the area manager\'s private phone number after disagreeing with a shift manager. What will you do?","options":["Offer the authorized escalation channel, record the complaint and protect private contact information","Ask the shift manager to arrange an official callback","Provide the publicly available customer support channel","Ask the customer to submit the complaint later","Share the private number without consent","Tell the customer there is no further escalation route"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Service recovery","prompt":"A family waited at a bay that had silently gone out of service and now insists the outlet wasted their time. What will you do?","options":["Apologize, guide them to a fair available bay and correct signage immediately","Explain the fault and arrange priority consistent with the queue","Offer a different available bay with a realistic wait estimate","Put up a notice after completing the current shift","Tell them they should have noticed the fault","Claim the bay was working when they arrived without checking"],"marks":[100,80,60,40,20,0],"bank_topic":"Customer service and attendant behaviour","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Water shortage","prompt":"During a water supply disruption a traveller finds the public washroom unusable. What will you do?","options":["Verify conditions, restrict unusable facilities, communicate an honest alternative and urgently escalate restoration","Inform the supervisor and post a temporary notice with an alternative if known","Apologize and explain the shortage while arranging cleaning","Tell the traveller to check again later","Leave the washroom available despite poor hygiene","Blame the traveller for expecting water"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cleaning access","prompt":"A woman asks to use a washroom while a cleaner is working and privacy is not assured. What will you do?","options":["Coordinate a safe private access arrangement or explain the brief wait respectfully","Ask the cleaner to notify you when the facility is ready","Direct her to an appropriate alternative facility","Tell her to wait without explaining why","Allow access without resolving privacy concerns","Ask her to use an inappropriate staff-only location"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Broken lock","prompt":"A customer reports the washroom door lock is broken despite the room being clean. What will you do?","options":["Take the affected room out of use where privacy cannot be assured and arrange repair and an alternative","Inform the supervisor and label the fault clearly","Offer another functional facility and report the defect","Ask the customer to check whether the door can be held closed","Leave the room open for all users without notice","Dismiss the complaint because the toilet itself works"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cleaning record discrepancy","prompt":"The washroom checklist is signed recently, but a customer shows a photo of an overflowing bin. What will you do?","options":["Inspect promptly, correct the condition and verify the checklist against actual work","Assign cleaning and notify the manager about the discrepancy","Apologize and arrange immediate attention","Ask the customer to show the photo to the cleaner","Rely on the signed checklist instead of inspecting","Alter the checklist to conceal the issue"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"No soap","prompt":"A parent complains there is no soap after the child used the washroom. What will you do?","options":["Replenish supplies where available, apologize and check the restocking routine","Notify the cleaner and provide a suitable available alternative","Report the missing item and give a realistic update","Tell the parent to ask at the shop","Assume customers bring their own soap","Claim soap is available without checking"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Queue at washroom","prompt":"A bus arrives and several travellers queue for one functioning washroom. What will you do?","options":["Manage the queue respectfully, verify facilities and communicate realistic waiting or alternatives","Ask staff to maintain orderly access and expedite authorized cleaning","Notify the supervisor about capacity and guide travellers","Allow the queue to form without assistance","Reserve the remaining facility for fuel-paying customers without verifying policy","Send people to unsafe restricted areas"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Washroom fee disagreement","prompt":"A visitor says someone demanded money to use a toilet, but there is no clear notice. What will you do?","options":["Verify the actual authorized arrangement, stop any unauthorized collection and document the complaint","Refer the claim to the dealer or supervisor and explain that it is being checked","Ask for the amount and location of the alleged collection","Tell the visitor to discuss it directly with the cleaner","Assume the fee is valid without checking","Demand a second payment to investigate"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wet floor","prompt":"A traveller nearly slips on water at the washroom entrance. What will you do?","options":["Prevent access to the affected area, arrange correction and provide a safe alternative","Warn users and summon staff to address the water","Notify the supervisor and monitor access until help arrives","Place a complaint note for the next shift","Offer an apology but leave access unchanged","Tell customers to step around the wet patch"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Accessible toilet","prompt":"A wheelchair user reaches a washroom whose approach is blocked by cleaning supplies. What will you do?","options":["Arrange immediate safe clearance, offer suitable assistance with consent and report the obstruction","Ask staff to clear the route and check the facility","Explain the obstruction and identify another accessible facility","Offer assistance without checking whether passage is safe","Suggest the customer use a narrow staff toilet","Tell the customer the property was not designed for them"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Persistent odor","prompt":"A driver reports strong odor after cleaning; staff say it is normal during summer. What will you do?","options":["Inspect the facility, address the underlying issue through maintenance and communicate a realistic update","Request a supervisor assessment and ensure the area is suitable for use","Arrange a further cleaning inspection","Record the complaint for the next routine maintenance round","Mask the odor without investigating","Insist that the driver\'s complaint is unreasonable"],"marks":[100,80,60,40,20,0],"bank_topic":"Public washrooms","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Declined fleet transaction","prompt":"A truck driver has a Fleet Card that is declined after fuel is dispensed; dispatch is unreachable. What will you do?","options":["Keep transaction evidence, verify the response through authorized channels and agree a documented authorized resolution","Contact the supervisor and permit only verified approved alternatives","Ask the driver to reach dispatch and explain the uncertainty","Wait for connectivity without documenting the sale","Treat the card\'s appearance as proof of approval","Record the declined transaction as paid"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet vehicle mismatch","prompt":"A card holder arrives in a vehicle different from the one shown in the available transaction information. What will you do?","options":["Verify permitted use through the authorized channel before accepting and offer legitimate alternatives","Ask the fleet representative to confirm eligibility with the supervisor","Explain the mismatch and hold the card transaction pending review","Ask the driver to explain the change and rely on their verbal assurance","Accept because the customer is from a known company","Change vehicle details to make the transaction pass"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet amount dispute","prompt":"A driver says the authorized limit was enough, but the terminal indicates otherwise. What will you do?","options":["Compare the verified authorization and requested amount; explain options within approved limits","Contact the relevant support channel and retain records","Ask the driver to obtain confirmation from their fleet office","Reduce the amount arbitrarily without consent","Assume the terminal is always correct and refuse discussion","Manually override the limit without authorization"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet receipt missing","prompt":"A driver needs a fleet transaction reference to reconcile the trip but the printed receipt is blank. What will you do?","options":["Retrieve the verified transaction reference through authorized records and arrange suitable documentation","Request supervisor assistance and log the missing receipt","Ask the customer to contact the fleet administrator with available details","Provide a handwritten note without checking the record","Tell the customer the authorization alone is sufficient","Print a different driver\'s receipt with private data"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet offline request","prompt":"A fleet driver insists that fuel be issued on trust during a terminal outage because he visits weekly. What will you do?","options":["Follow the authorized outage arrangement, verify eligibility and document any permitted alternative","Call the supervisor to confirm an approved payment route","Explain the outage and offer another payment method","Ask him to wait until the terminal returns without updates","Accept an informal verbal promise based on familiarity","Create a fictitious successful card transaction"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet duplicate charge","prompt":"The fleet administrator calls about two apparent debits for one truck visit. What will you do?","options":["Match both references to sales records, escalate reconciliation and avoid exposing unrelated data","Record the complaint and request the relevant authorized transaction evidence","Ask the driver to provide receipts for investigation","Tell the administrator duplicate entries usually clear themselves","Offer repayment without verifying whether two debits settled","Delete one transaction record to balance the report"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet shift handover","prompt":"A card dispute remains unresolved at shift change and the incoming cashier says it belongs to the earlier team. What will you do?","options":["Document the pending transaction and transfer ownership with an agreed update to the customer","Ask the manager to supervise handover and preserve records","Leave a clear note with contact information for the next shift","Ask the customer to wait for the outgoing cashier tomorrow","Mark the dispute resolved because the shift ended","Remove the transaction from the shift report"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet data request","prompt":"A person claiming to be a fleet manager requests a driver\'s entire month of fueling records by WhatsApp. What will you do?","options":["Verify authority and use the approved secure disclosure channel limited to necessary records","Refer the request to authorized fleet support","Ask for an official request before any disclosure","Share only a recent transaction without verifying authority","Send a screenshot of the monthly log","Give the caller credentials to retrieve records directly"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet partial approval","prompt":"The fleet terminal appears to authorize less than the driver\'s requested purchase. What will you do?","options":["Confirm the actual approved value and agree the remaining amount or adjusted purchase before proceeding","Ask support to clarify the status and explain it to the driver","Offer a permitted separate payment arrangement after verification","Assume the driver intended the approved value","Proceed with the full purchase expecting later adjustment","Record a higher approved amount than shown"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet card damaged","prompt":"A regular commercial driver presents a worn card that repeatedly fails to read. What will you do?","options":["Use only authorized verification or payment alternatives and refer the card replacement issue","Ask fleet support to clarify valid options","Explain the problem and offer a different permitted payment method","Repeat the failed attempt several times without checking status","Accept a photograph of the damaged card as authorization","Enter invented card details to complete the sale"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO Fleet Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash apparent debit","prompt":"A customer receives a debit notification but the terminal shows failure. What will you do?","options":["Verify payment status through approved records before any repeat charge and document the dispute","Ask the supervisor to reconcile the references and communicate next steps","Record the notification reference and direct the customer to support","Ask the customer to retry immediately because the terminal says failed","Assume the notification is false without investigation","Demand another payment and discard the first transaction record"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash low balance","prompt":"A rider expects his DigiCash balance to cover the full purchase but the terminal indicates insufficient funds. What will you do?","options":["Verify the amount and agree an authorized alternative with clear customer consent","Explain the observed status and offer a permitted payment option","Ask the customer to check balance through the official channel","Ask the rider to return another day without discussing options","Promise to adjust the balance manually","Declare payment successful without authorization"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash replacement","prompt":"A customer asks the attendant to help replace a lost DigiCash card and offers personal details publicly. What will you do?","options":["Direct them to the official replacement channel and protect their personal information","Ask the supervisor to explain verified support options privately","Provide the authorized contact information","Collect only contact details for a callback without confirming the process","Write sensitive details on an exposed counter sheet","Ask for secret credentials to process the replacement"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash delayed reversal","prompt":"A customer returned three days after an apparent unsuccessful payment, saying the balance is still reduced. What will you do?","options":["Retrieve verified references, escalate reconciliation and give a documented follow-up path","Record the original transaction and ask authorized support for status","Explain the distinction between a pending and confirmed payment without guessing this status","Ask the customer to keep waiting without tracking the case","Offer cash immediately without checking liability","Tell the customer to report a successful payment as fraudulent"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash unfamiliar user","prompt":"An elderly customer has never used his card and asks staff to complete everything for him. What will you do?","options":["Explain the approved steps and let the customer retain control of any secret credentials","Arrange trained staff assistance with consent and without viewing secrets","Offer another available payment method if the customer prefers","Tell the customer to read the instructions unaided","Ask the customer to disclose a PIN so staff can help","Keep the card for later processing"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash terminal queue","prompt":"The card terminal stops responding while a number of prepaid customers wait. What will you do?","options":["Check status before retries, communicate delays and organize safe alternatives where authorized","Escalate the terminal issue and direct customers to other functional service points","Explain the issue and offer an approved alternative payment method","Keep retrying transactions while the queue grows","Tell customers their prepaid balances are unusable","Mark unverified transactions as paid"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash cashback claim","prompt":"A customer claims a benefit shown in a screenshot should apply to his DigiCash purchase. What will you do?","options":["Check eligibility using current authorized information and explain the outcome without promising exceptions","Ask support or a supervisor to verify the screenshot","Provide an official channel for a claim","Tell the customer all benefits are automatic without checking","Offer an unofficial discount to prevent a complaint","Fabricate a promotional eligibility record"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash third-party request","prompt":"A customer asks staff to use someone else\'s card shown in a phone image. What will you do?","options":["Verify whether that method is authorized and decline unverified payment while offering alternatives","Refer to the supervisor and official card support before processing","Explain that a phone image alone cannot establish authorization","Ask the customer for verbal confirmation from the card owner","Accept the image because the balance seems sufficient","Ask for the absent owner\'s secret credentials"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash receipt amount","prompt":"A customer notices that his receipt amount differs from his intended purchase. What will you do?","options":["Check dispenser, payment and receipt records together and resolve through authorized channels","Ask the shift supervisor to reconcile the records with the customer","Record the concern and provide a follow-up reference","Explain that printed receipts are usually accurate without checking","Offer a rough adjustment to end the discussion","Change the printed amount without reconciling records"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"DigiCash training gap","prompt":"Two attendants give contradictory instructions for card payment and the customer loses confidence. What will you do?","options":["Have a trained colleague take over, verify current instructions and brief both attendants","Apologize and ask the supervisor to clarify the procedure","Provide an official help channel for the customer","Allow whichever attendant seems more confident to proceed","Blame one attendant in front of the customer","Invent a procedure that sounds convenient"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO DigiCash Cards","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Viscosity question","prompt":"A driver asks for the cheapest lubricant despite uncertainty about the vehicle\'s specification. What will you do?","options":["Check the vehicle requirements and verified product information before recommending compatible choices","Refer to the vehicle handbook or trained lubricant staff","Explain the importance of specification and offer to check availability","Recommend a popular grade without confirming compatibility","Choose whichever product has a higher margin","Guarantee the cheapest grade is suitable for every engine"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Suspected counterfeit","prompt":"A customer worries that a lubricant pack looks different from his previous purchase. What will you do?","options":["Preserve the pack and batch details, verify authorized supply and escalate without making an unsupported claim","Ask the supervisor to check stock and product information","Explain that appearance can change but arrange verification","Tell the customer packaging differences are normal without checking","Ignore the concern because the seal appears intact","Replace the product and destroy the questioned pack"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Leaking pack","prompt":"A sealed lubricant container is leaking on a display shelf beside stock for sale. What will you do?","options":["Remove affected stock from sale, address the area safely and document the quality issue","Notify the manager, separate the pack and check nearby stock","Offer the customer an undamaged verified product","Wipe the pack and leave it for later inspection","Sell the leaking pack at a discount without approval","Transfer its contents into another pack for sale"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Product unavailable","prompt":"A customer wants a specific PSO lubricant grade that is out of stock and has a long journey ahead. What will you do?","options":["Check compatible options against verified requirements or direct the customer to authorized availability","Offer to check another outlet for the required grade","Explain the shortage and avoid an unsupported substitute","Suggest a similar-looking pack without checking requirements","Insist the customer buy available stock","Claim a different grade is identical without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Batch identification","prompt":"A mechanic requests lubricant batch details after reporting unusual performance. What will you do?","options":["Document product and usage details, preserve evidence and refer the claim for authorized technical review","Verify batch and sale records and arrange a supervisor response","Provide an official technical support channel","Ask the mechanic to monitor the vehicle and return later","Blame the mechanic\'s work before investigating","Conceal the batch information"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Seal dispute","prompt":"A customer spots a damaged seal just after buying lubricant but before using it. What will you do?","options":["Check the receipt and seal condition, isolate suspect stock and follow approved resolution","Ask the manager to inspect and document the complaint","Offer a verified undamaged pack if authorized","Suggest the customer assess the contents personally","Dismiss the issue because the outer cap is present","Reseal the pack and sell it again"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Product claim","prompt":"An attendant tells a customer a premium oil will certainly double engine life. What will you do?","options":["Correct the unsupported claim, use verified product information and coach the attendant","Arrange trained staff to explain realistic suitability","Ask the supervisor to review the claim","Say performance depends on the vehicle but leave the guarantee uncorrected","Repeat the claim as a sales technique","Invent technical test results to support it"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Mixed stock","prompt":"A dealer finds two similar lubricant packs mixed on a shelf with different specifications. What will you do?","options":["Separate and verify stock labels, correct the display and check any potentially affected sales","Ask the manager to reconcile the shelf and inventory","Move the packs to clearly separate shelves after verification","Place a temporary generic sign until the shift ends","Sell both under one product description","Relabel product specifications to simplify stock handling"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wholesale demand","prompt":"A mechanic wants a large purchase and asks for a discount not listed in the current authorized offer. What will you do?","options":["Verify permitted commercial terms and provide a transparent authorized quotation","Refer the request to the dealer for authorized consideration","Explain the current documented price and available options","Promise to discuss a discount after payment","Offer an unofficial discount from unrecorded cash","Issue a misleading receipt to justify a discount"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer returns opened oil","prompt":"A customer returns a partly used pack, claiming it was the wrong grade recommended by the outlet. What will you do?","options":["Review the recommendation, receipt and product evidence and refer for a fair authorized resolution","Document the complaint and seek technical and manager review","Explain why an opened product requires examination","Decline immediately because the pack is open","Replace it without checking the complaint or records","Return the opened pack to saleable stock"],"marks":[100,80,60,40,20,0],"bank_topic":"PSO lubricants","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Old shelf label","prompt":"A lubricant can and shelf label show a lower price than the verified updated selling record; the customer objects. What will you do?","options":["Verify the authorized price and applicable display or consumer requirements, escalate discrepancy and explain before sale","Ask the supervisor to confirm the price and arrange correction","Show the verified update and offer the option not to buy pending resolution","Quote the computer price without investigating the label","Promise a discount without approval","Cover the old label secretly after the complaint"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Old printed higher price","prompt":"The old printed price exceeds the revised authorized price and a cashier proposes charging the higher amount. What will you do?","options":["Verify the current authorized price, stop incorrect billing and correct customer communication","Ask the supervisor to confirm and review affected sales","Use the verified selling record and provide a clear receipt","Delay the decision until the cashier finishes the rush","Charge whichever price benefits the outlet","Alter the receipt so the customer cannot see the difference"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Mixed-price packs","prompt":"Two identical lubricant packs carry different old stickers and a customer selects the cheaper one. What will you do?","options":["Verify SKU and current authorized price, address the discrepancy fairly and coordinate display correction","Ask a supervisor to review both stickers and price records","Explain the difference and check the applicable resolution before payment","Remove one pack without explanation","Charge based on whichever sticker the cashier notices","Swap stickers between packs to avoid questions"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Price update during purchase","prompt":"The authorized price changes while a customer is waiting for his lubricant purchase to be billed. What will you do?","options":["Verify the effective time and applicable transaction rules, communicate the confirmed price before charging","Ask the supervisor to establish which price applies to the pending sale","Explain the change and allow the customer to decide after verification","Apply the latest display automatically without reviewing timing","Choose the higher price to protect margin","Backdate the transaction to justify a preferred price"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Old price reimbursement","prompt":"A customer brings a receipt from yesterday and says the current lower price proves he was overcharged. What will you do?","options":["Verify transaction time, applicable price then and any actual discrepancy before authorized resolution","Escalate the receipt for price history review","Explain that prices may change and offer documented verification","Reject the complaint without checking the earlier price","Refund the difference automatically without checking records","Change yesterday\'s invoice to match today\'s price"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Dealer price memo pending","prompt":"A dealer says he saw a price update in a group chat but his outlet\'s official confirmation is missing. What will you do?","options":["Verify the price through an authorized channel before changing sales and document the uncertainty","Ask management to clarify and keep the dealer informed","Review existing authorized records and await confirmation","Apply the forwarded message temporarily","Use whichever price other nearby dealers are charging","Create a price memo to justify the change"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Sticker correction","prompt":"Staff propose placing a new price sticker over an old printed price without confirming display requirements. What will you do?","options":["Check the permitted relabeling and applicable requirements with management before correcting displays","Escalate the issue and separate affected stock pending instructions","Ensure staff communicate verified prices clearly while awaiting guidance","Replace shelf labels but ignore pack discrepancies","Allow staff to cover any conflicting printed information","Remove product identification along with the old price"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Counter dispute","prompt":"A customer has already paid but notices an old lower price on the can before leaving. What will you do?","options":["Review the billed price and applicable display requirements, document the discrepancy and seek authorized resolution","Ask the manager to verify pricing and explain options","Record the complaint and offer an appropriate follow-up reference","Say the receipt makes the matter final without review","Promise repayment from the cashier\'s pocket","Discard the can\'s price label to prevent further dispute"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Price display across shifts","prompt":"Morning and evening staff quote different prices for the same lubricant SKU. What will you do?","options":["Verify the authorized update, align both shifts and inspect affected transactions","Ask management to issue a clear confirmed price list","Correct the point-of-sale display and brief cashiers","Advise customers to ask the shift manager each time","Allow each shift to choose its own price","Conceal the inconsistent records"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Trade buyer negotiation","prompt":"A workshop owner demands old printed price on all remaining cases because he bought at that rate last week. What will you do?","options":["Verify current authorized terms and applicable display requirements, explain the position and seek authorized commercial resolution","Refer the bulk negotiation to the dealer with the documented price details","Offer a clear quote and allow time for a decision","Promise to match the old price if he buys enough","Make an undocumented adjustment outside authorized pricing","Record different quantities to hide the discount"],"marks":[100,80,60,40,20,0],"bank_topic":"Old printed lubricant price versus revised authorized price","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"SMS versus terminal","prompt":"A bank SMS says money was deducted, but the POS device prints a failed receipt. What will you do?","options":["Check the original transaction through authorized settlement records before any repeat and log the dispute","Ask the supervisor to reconcile terminal and bank references","Record the reference and direct the customer to bank support","Try the same card again without verifying status","Demand cash and tell the customer the SMS is irrelevant","Mark an unverified payment as settled"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Network outage","prompt":"A POS terminal goes offline after the cashier enters the payment amount. What will you do?","options":["Confirm whether any transaction was initiated and agree a verified alternative before proceeding","Involve the supervisor and communicate the uncertainty","Ask the customer to wait while connectivity is checked","Restart and repeat payment without checking the original reference","Assume the bank will settle later","Write a false authorization number"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Contactless dispute","prompt":"A customer challenges the contactless payment amount after seeing a notification. What will you do?","options":["Check the receipt and verified authorization, document and escalate any mismatch","Ask the cashier to compare the sale amount with payment records","Offer a complaint reference and bank contact channel","Explain contactless payments cannot usually be amended without checking","Offer an unrecorded cash adjustment","Remove the receipt from the customer\'s possession"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"QR screenshot","prompt":"A buyer shows a screenshot of an instant payment but the merchant account shows no credit. What will you do?","options":["Verify the actual receipt through authorized merchant records and explain alternatives if unresolved","Ask the supervisor to confirm the reference and wait for verified status","Explain that the screenshot alone cannot confirm receipt","Accept a second screenshot from the customer","Trust the image because the payer is a regular customer","Manually enter an imaginary credit in the ledger"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Duplicate tap","prompt":"A customer tapped twice after a slow POS response and now sees two debits. What will you do?","options":["Reconcile both transaction references and arrange authorized dispute handling","Ask the bank support channel and keep the customer updated","Record the duplicate claim and request receipts","Ask the customer to wait without logging the issue","Refund immediately from the till before verification","Delete one payment entry from the system"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Card privacy","prompt":"An attendant offers to take the customer\'s bank card out of sight to speed up payment. What will you do?","options":["Keep the cardholder in control of the authorized payment process and protect credentials","Ask a supervisor to arrange a visible secure payment point","Explain why customers should retain control of their card","Allow the attendant to proceed if the customer appears comfortable","Write down the card details for later charging","Ask the customer to disclose the PIN"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Split payment","prompt":"A customer wants to pay partly in cash and partly by bank card, but the cashier is unsure how to record it. What will you do?","options":["Verify permitted split payment and reconcile both portions before issuing a receipt","Ask the supervisor to explain an authorized process","Offer a single alternative method if split payment is unavailable","Accept the two amounts and reconcile at shift end","Record the whole amount under one method despite mismatch","Use another customer\'s card transaction to balance the sale"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Unfamiliar wallet","prompt":"A customer asks to transfer money to an attendant\'s personal mobile wallet when the official POS fails. What will you do?","options":["Decline unauthorized personal collection and offer verified merchant payment alternatives","Ask the manager to confirm the approved outage procedure","Explain the official payment options and expected delay","Accept the transfer if the attendant promises to deposit it","Tell the customer personal wallets are equivalent to merchant accounts","Ask the customer to send money to a third party"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Refund destination","prompt":"A payer requests a cash refund for a suspected overcharge made on a bank card. What will you do?","options":["Verify settlement and use the authorized refund or dispute route linked to the original payment","Ask the supervisor and bank support to review the evidence","Log the claim and explain why verification is necessary","Promise a cash refund before records are checked","Make a cash payment from personal funds","Change records to show cash rather than card"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Card surcharge allegation","prompt":"A motorist says the cashier demanded an extra charge before using a bank card. What will you do?","options":["Verify transaction and applicable authorized payment terms, address any improper collection","Ask the supervisor to investigate and show confirmed terms","Record the allegation and offer the official complaint route","Tell the customer other shops charge extra too","Assume the cashier\'s demand is valid","Add an unrelated item to the receipt to hide the charge"],"marks":[100,80,60,40,20,0],"bank_topic":"Bank card and digital payment disputes","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Motorcycle queue","prompt":"Motorcyclists and cars are competing for the same available bay during morning rush. What will you do?","options":["Arrange orderly safe lanes by available capacity and communicate a fair order","Ask a marshal to guide vehicles without blocking exits","Open another authorized available bay if staffing permits","Let customers negotiate order themselves","Favor larger vehicles because they buy more fuel","Allow vehicles to obstruct emergency access"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Faulty dispenser","prompt":"A dispenser stops working with five customers already waiting behind it. What will you do?","options":["Secure the unavailable bay, redirect customers fairly and update signage","Ask a colleague to guide the existing queue to functioning bays","Inform the supervisor and explain the delay","Let waiting customers discover the fault individually","Prioritize new arrivals at the working bay","Continue directing vehicles to the faulty dispenser"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fuel availability rumor","prompt":"Customers arrive in large numbers after a rumor of upcoming fuel price changes. What will you do?","options":["Communicate verified availability and manage queues safely without speculating on prices","Arrange supervised traffic control and report pressure to management","Share confirmed operating information and expected delays","Repeat the rumor while asking customers to queue","Give priority to customers buying larger amounts","Promise unlimited supply without verifying stock"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Delivery access","prompt":"A tanker arrives while vehicles queue across the designated access route. What will you do?","options":["Coordinate with authorized site staff to keep access clear and manage customers under site controls","Ask the supervisor to reorganize the queue before allowing the next operation","Communicate the delay and redirect traffic to safe positions","Ask drivers to move only when the tanker approaches","Keep the queue unchanged to preserve sales","Let vehicles block the controlled delivery area"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer queue dispute","prompt":"Two drivers argue about who arrived first after lanes merge. What will you do?","options":["De-escalate, verify order where possible and apply a consistent fair arrangement","Ask a supervisor to mediate and communicate the decision","Separate the vehicles safely and establish an agreed order","Serve whichever driver speaks first","Give priority to the angrier driver","Invite the drivers to resolve the argument without staff"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Queue blocking road","prompt":"Vehicles waiting at an outlet are backing onto a busy Karachi road. What will you do?","options":["Escalate and manage entry within approved traffic controls, communicate capacity constraints","Ask staff to keep the entrance and exit clear under supervision","Guide arriving drivers to safe available waiting arrangements","Continue admitting customers until all bays are full","Tell drivers to wait on the roadway indefinitely","Direct vehicles against traffic without authorization"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shift change rush","prompt":"Several attendants leave for shift change just as customers arrive in large numbers. What will you do?","options":["Coordinate staggered handover and maintain safe staffed capacity","Ask the supervisor to redeploy trained staff and communicate delays","Temporarily restrict bays without sufficient staff","Let incoming staff sort it out without handover","Ask exhausted staff to continue indefinitely","Open unattended bays to shorten the queue"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Reserved bay confusion","prompt":"A customer sees an empty marked bay and demands access despite a temporary restriction. What will you do?","options":["Verify the restriction, explain it respectfully and direct the customer to an eligible bay","Ask the supervisor whether the restriction can be lifted safely","Offer the shortest available valid queue","Say the bay is reserved without explaining the reason","Allow access because the customer is impatient","Remove the restriction without authorization"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Emergency exit blockage","prompt":"A waiting driver parks across an exit to stop others cutting the line. What will you do?","options":["Calmly request safe repositioning and restore clear exit access with staff support","Ask a marshal to reorganize surrounding vehicles","Explain the access concern and notify the supervisor","Ask drivers to move when an exit is needed","Leave the driver there to avoid confrontation","Use the blocked exit as extra queue space"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Service fairness","prompt":"A dealer wants attendants to prioritize full-tank sales over small motorcycle purchases to improve throughput. What will you do?","options":["Explain fairness, propose safe capacity-based routing and measure actual throughput","Ask management to review the proposed queue policy","Arrange separate compatible service lanes where authorized","Suggest trying priority informally during quiet periods","Always serve larger purchases first","Turn away small-value customers without legitimate grounds"],"marks":[100,80,60,40,20,0],"bank_topic":"Queue management","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Roadside breakdown","prompt":"A rider says his motorcycle ran out nearby and brings a loose plastic water bottle for petrol. What will you do?","options":["Decline the prohibited container, explain the safety concern and direct him to an approved assistance route","Request the supervisor\'s help to explain authorized alternatives","Offer directions to appropriate assistance without dispensing","Tell him to bring a different ordinary bottle later","Agree to dispense a small quantity as an exception","Allow dispensing because the rider says it is urgent"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Repeated bottle customer","prompt":"A familiar customer says another shift sold fuel in his loose plastic bottle yesterday. What will you do?","options":["Explain the restriction consistently, decline and report the claimed inconsistency for review","Ask the supervisor to reinforce the approved practice","Offer an authorized alternative route and document the complaint","Ask him to return when the earlier attendant is present","Make an exception to keep his business","Hide the sale from shift records"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Dealer pressure","prompt":"A dealer asks staff to fill an ordinary loose plastic container for an important customer. What will you do?","options":["Maintain the stated restriction, explain the safety concern and escalate pressure through authorized channels","Ask management to confirm an acceptable alternative","Decline the transaction and refer the customer to assistance","Wait until the dealer is absent to decide","Comply because the dealer controls the outlet","Ask someone else to perform the prohibited sale"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Group request","prompt":"Several riders arrive with loose plastic bottles during a local fuel shortage. What will you do?","options":["Decline consistently, manage the crowd calmly and escalate if needed while offering safe authorized options","Ask the supervisor to communicate the restriction to the group","Explain the restriction and direct people to appropriate assistance","Handle each complaint without communicating the common rule","Make exceptions for those who waited longest","Dispense into the bottles to disperse the crowd"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Container ambiguity","prompt":"A customer presents an unfamiliar container and claims it is approved for fuel. What will you do?","options":["Pause the sale until staff can verify the container and authorized procedure","Ask a competent supervisor to check suitability","Explain that the container cannot be accepted pending verification","Assume it qualifies because it looks robust","Rely solely on the customer\'s assurance","Treat an ordinary plastic bottle as equivalent"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Livelihood argument","prompt":"A delivery rider says refusing his loose bottle will make him miss his next assignment. What will you do?","options":["Acknowledge the hardship while maintaining the restriction and offer an authorized assistance path","Ask a supervisor to help identify an appropriate alternative","Explain the reason respectfully and decline the sale","Tell the rider to try another station","Make a small exception due to economic hardship","Encourage him to conceal the bottle from the manager"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Parent request","prompt":"A parent wants petrol in a drink bottle for a stranded family member. What will you do?","options":["Decline the unsafe container and help identify approved roadside assistance","Escalate to the supervisor if the customer needs additional help","Explain the restriction and provide a useful authorized contact","Refuse without explanation and end the conversation","Accept because the family is stranded","Fill the drink bottle and label it later"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Emergency pressure","prompt":"A caller asks outlet staff to prepare fuel in a loose plastic bottle before he arrives, citing an urgent generator need. What will you do?","options":["Explain that the prohibited container cannot be used and seek an authorized alternative","Refer the request to the site supervisor","Advise the caller to confirm appropriate assistance before travelling","Say staff will decide when he arrives","Prepare the bottle to save time","Arrange an undocumented pickup"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Receipt objection","prompt":"A customer argues that a full receipt should make the loose-bottle purchase acceptable. What will you do?","options":["Clarify that payment documentation does not remove the container restriction and offer authorized alternatives","Ask the supervisor to explain the relevant procedure","Decline and provide a complaint route if requested","Say receipts are not available for bottle sales","Allow the purchase if the receipt is signed","Record the transaction as a vehicle sale to bypass controls"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Staff inconsistency","prompt":"A trainee has just accepted an ordinary bottle for a customer and another customer requests the same. What will you do?","options":["Stop further prohibited transactions, involve the supervisor and address the situation under site procedures","Brief the trainee and explain consistent service to the waiting customer","Report the observation and decline the new request","Correct the trainee privately later but ignore the new request","Permit more sales to avoid unequal treatment","Conceal the initial transaction"],"marks":[100,80,60,40,20,0],"bank_topic":"Prohibited loose plastic fuel containers","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wrong grade noticed","prompt":"An attendant realizes that the dispensed product may not match the driver\'s requested fuel. What will you do?","options":["Stop the affected operation safely, prevent further use pending authorized assessment, document and escalate immediately","Notify the supervisor and keep the vehicle in a safe managed situation","Explain the issue and collect transaction details for assistance","Ask the customer to contact a workshop without coordinating the response","Suggest continuing the journey to see whether a problem occurs","Conceal the suspected mismatch"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Disputed confirmation","prompt":"A driver says he asked for diesel; the attendant says he asked for petrol, and evidence is inconclusive. What will you do?","options":["Prioritize safety, preserve evidence and obtain authorized technical and complaint assessment without assigning blame","Involve the manager and document both accounts","Ask both parties for receipts and witness details","Debate who gave the wrong instruction before addressing the risk","Blame the customer immediately","Modify the transaction record to support staff"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fleet misfuel complaint","prompt":"A commercial driver reports the wrong product after a colleague refueled the truck at your outlet. What will you do?","options":["Escalate the potential misfuel promptly, preserve product and transaction evidence and coordinate authorized assistance","Contact the fleet representative through a verified channel and document the report","Ask the driver to share the relevant receipt and stop assuming suitability","Ask him to return to the outlet to demonstrate the issue","Reject the claim because a different driver purchased fuel","Promise an undocumented settlement"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Near miss","prompt":"A rider notices the attendant reaching for a different product before dispensing begins. What will you do?","options":["Pause, verify the correct product and amount with the rider, and record the near miss for learning","Thank the rider and have another attendant confirm the correct selection","Correct the selection and brief the attendant","Proceed after the rider points to a different nozzle without verbal or visual confirmation","Dismiss the rider\'s concern because no fuel entered","Pressure the attendant to hurry without verification"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Vehicle unfamiliarity","prompt":"A rental-car driver is uncertain whether the vehicle uses diesel or petrol. What will you do?","options":["Do not guess; assist in verifying the vehicle\'s required fuel before service","Ask the driver to confirm with rental support or vehicle documentation","Explain that staff can wait while the driver checks","Suggest the most common fuel for similar cars","Choose based on the appearance of the vehicle","Dispense a small quantity to test suitability"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wrong fuel at another outlet","prompt":"A customer arrives alleging another retailer\'s site dispensed the wrong fuel and demands your outlet repair it. What will you do?","options":["Acknowledge the risk, direct the customer to appropriate authorized assistance and document only verified facts","Ask the supervisor to identify suitable support channels","Provide the appropriate complaint contact and avoid assigning blame","Suggest checking the disputed receipt later","Promise your outlet will cover the repair without authorization","Give unverified instructions to operate the possibly misfueled vehicle"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Misfuel cost dispute","prompt":"After a suspected misfuel, the customer requests immediate reimbursement for a predicted engine repair. What will you do?","options":["Escalate the safety and technical issue, retain evidence and explain the authorized claim review","Ask management to arrange assessment and document expenses claimed","Acknowledge the claim and provide a formal follow-up path","Negotiate a rough amount before technical assessment","Promise complete reimbursement without authority","Destroy the receipt to avoid a claim"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Nozzle signage","prompt":"Staff notice customers frequently confuse products because a dispenser label is unclear. What will you do?","options":["Report the labeling concern, prevent ambiguous service and verify product selection until resolved through authorized controls","Ask the supervisor to review signage and brief attendants","Implement clear verbal confirmation and arrange proper label correction","Rely only on attendant experience","Use a handwritten unverified product label indefinitely","Ignore the issue until an actual misfuel occurs"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer wants quick departure","prompt":"A driver in a hurry reports possible wrong fueling and insists the outlet need not investigate. What will you do?","options":["Explain the risk and arrange authorized assistance while documenting the customer\'s concern","Ask the supervisor to clarify safe next steps promptly","Record the suspected error and urge appropriate technical assessment","Ask the customer to sign a note and leave without addressing risk","Treat urgency as evidence the concern is minor","Assure the vehicle is safe without technical verification"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Recurring misfuel complaints","prompt":"Two different customers report similar product-selection misunderstandings within a week. What will you do?","options":["Escalate both cases, review dispenser identification and confirmation practices, and verify corrective measures","Ask management to review records and train involved staff","Log complaints and discuss them at shift briefing","Handle each complaint independently without trend review","Blame unfamiliar customers","Remove complaint records to improve performance statistics"],"marks":[100,80,60,40,20,0],"bank_topic":"Wrong fuel dispensing","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"First report","prompt":"A customer says his vehicle stalled after fueling and suspects water, but there is no test evidence yet. What will you do?","options":["Record the claim, escalate promptly, preserve evidence and apply authorized product-quality controls","Ask the manager to arrange competent quality review and communicate the process","Collect receipt and vehicle details for investigation","Suggest monitoring further reports before escalating","Blame the vehicle without evidence","Assure the fuel is clean without verification"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Multiple reports","prompt":"Three drivers complain of similar symptoms after purchasing from the same outlet that morning. What will you do?","options":["Escalate immediately and prevent further suspected product exposure under authorized site quality procedures","Notify management and preserve linked transaction records for assessment","Document all reports and seek urgent quality verification","Wait for a fourth independent complaint","Offer discounts while continuing normal service without assessment","Suppress the repeated reports"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Rain-related concern","prompt":"After heavy rain a customer asks whether water could have entered the outlet\'s fuel system. What will you do?","options":["Acknowledge the concern, verify current authorized inspection records and refer uncertainty for assessment","Ask competent site staff to check relevant records and explain verified results","Provide the complaint channel for any observed symptoms","Assume rain alone proves contamination","Dismiss the concern because the station has a canopy","Guarantee fuel quality without checking"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer sample","prompt":"A driver presents a bottle of unknown liquid and says it came from his tank after fueling. What will you do?","options":["Treat it as unverified evidence, protect safety and arrange authorized handling and investigation","Ask the supervisor to document provenance and seek technical review","Record the customer\'s account and transaction reference","Judge the liquid\'s quality by appearance alone","Assume the customer fabricated the sample","Handle or dispose of the unknown liquid casually"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Timing complaint","prompt":"A customer\'s symptoms began two days after a purchase and he also fueled elsewhere. What will you do?","options":["Document all relevant purchases, seek authorized evidence-based assessment and avoid assuming causation","Ask for receipts and refer the concern to quality support","Explain that timing alone cannot establish cause","Reject the case because other purchases occurred","Promise liability based on the first purchase","Tell the customer to discard evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Staff observation","prompt":"An attendant reports an unusual appearance in a permitted quality check; the dealer wants sales to continue. What will you do?","options":["Escalate the observation and act under authorized quality and safety controls pending competent assessment","Ask the supervisor to secure records and urgently involve quality staff","Document the observation and request clarification","Wait until the next routine inspection","Ignore it because there are no complaints","Alter the check record to show a normal result"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer livestream","prompt":"A customer publicly alleges water adulteration and names the outlet before any investigation. What will you do?","options":["Acknowledge the allegation, prioritize quality assessment and issue only verified information through authorized channels","Refer management to address the public claim and preserve underlying evidence","Provide a formal complaint route without debating online","Post that the customer is mistaken without checking","Promise a payout in exchange for deleting the video","Share private transaction data publicly"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Delivery overlap","prompt":"A dealer says contamination allegations appeared around a recent product delivery. What will you do?","options":["Preserve delivery and sales records and request competent assessment of the affected product and timing","Ask management to investigate the delivery and customer claims together","Document the delivery reference and arrange quality escalation","Assume the delivery caused the problem","Blame the transporter before investigation","Change delivery timestamps to remove the apparent link"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Independent workshop report","prompt":"A mechanic gives a customer a verbal opinion that water was in the fuel, without supporting records. What will you do?","options":["Seek documented findings and traceable evidence, then coordinate authorized quality and claim review","Record the mechanic\'s details and refer the claim to management","Ask the customer for available supporting documentation","Reject all workshop opinions automatically","Treat the opinion as conclusive proof of source","Ask the mechanic to change the opinion"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Restoration confidence","prompt":"After a quality issue is investigated, staff want to reassure customers before management confirms restoration. What will you do?","options":["Communicate only verified status and wait for authorized clearance before claiming resolution","Ask management for a confirmed customer communication","Explain that checks are underway and provide a follow-up channel","Say the matter is probably resolved","Claim all affected product was safe throughout","Publish invented laboratory results"],"marks":[100,80,60,40,20,0],"bank_topic":"Suspected water contamination","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Quantity suspicion","prompt":"A motorcyclist says his tank gauge barely moved after purchasing fuel and alleges short delivery. What will you do?","options":["Listen, preserve transaction records and arrange an authorized quantity verification without relying on the gauge alone","Ask the supervisor to review the dispenser and receipt details","Explain gauge limitations and provide a formal complaint path","Ask the rider to estimate how much fuel he received","Reject the complaint because gauges are imprecise","Claim a test was performed when it was not"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Zero display allegation","prompt":"A car driver says the attendant did not show a zero reading before starting. What will you do?","options":["Check available transaction evidence, arrange authorized review and reinforce confirmation practice","Request supervisor review and record the customer\'s account","Apologize for the communication lapse and explain the complaint route","Tell the customer zeroing is automatic without verifying","Accept the attendant\'s account without checking","Erase transaction details to avoid questions"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Dispenser check request","prompt":"A customer asks staff to demonstrate quantity accuracy immediately during peak traffic. What will you do?","options":["Arrange an authorized quantity check through competent staff in a suitable controlled setting","Explain the process and ask the supervisor to schedule prompt verification","Record the complaint and give a clear escalation path","Ask the customer to return after the rush without a reference","Conduct an improvised check with unsuitable equipment","Declare accuracy without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fuel theft allegation","prompt":"A dealer claims night-shift staff are stealing fuel based on a single stock discrepancy. What will you do?","options":["Protect records, review reconciliations and arrange an impartial evidence-based investigation","Ask management to examine stock and sales records and preserve relevant evidence","Record the discrepancy and seek further verified information","Start informal questioning before reconciling records","Deduct pay immediately without establishing responsibility","Publicly identify an employee as a thief without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Video evidence","prompt":"A customer shares video of a transaction and argues it proves deliberate short delivery. What will you do?","options":["Preserve the footage with consent where appropriate, compare verified records and arrange independent review","Ask the manager to gather relevant evidence and investigate","Record the allegation and explain the formal review process","Debate the video\'s interpretation in front of others","Insist it cannot show anything useful","Request deletion as a condition for assistance"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Stock shortage","prompt":"A dealer reports losses and wants all missing fuel assigned to the cashier\'s shift. What will you do?","options":["Review the full reconciliation and relevant operating records before attributing any loss","Ask the responsible managers to investigate possible causes","Log the loss and preserve shift reports","Split the loss across shifts without evidence","Assign all variance to the cashier immediately","Edit records to force the expected balance"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Quantity at different price","prompt":"A customer compares litres purchased at two different prices and suspects less fuel was dispensed. What will you do?","options":["Verify price, amount and recorded volume, explain the comparison and arrange review if unresolved","Ask the supervisor to reconcile receipts and dispenser data","Explain the amount-volume relationship using verified prices","Assume the complaint is caused by price change","Refuse review because the customer is mistaken about arithmetic","Invent a conversion to justify the difference"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Rider says previous outlet cheated","prompt":"A rider asks for extra fuel at your outlet to compensate for alleged short dispensing elsewhere. What will you do?","options":["Acknowledge the concern, provide normal verified service and direct the separate allegation to the correct channel","Refer the customer to management for help locating the relevant complaint route","Explain that the transaction must reflect the amount actually sold","Offer to pass the concern to a colleague later","Provide unrecorded extra fuel to satisfy the rider","Record another transaction as compensation"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Suspected collusion","prompt":"A supervisor notices irregular refunds associated with repeated customer shortage complaints. What will you do?","options":["Preserve evidence, restrict unauthorized changes and refer for fair investigation","Ask management to review the patterns and reconcile the records","Document suspicious entries without naming anyone prematurely","Question one cashier before reviewing the full pattern","Accuse employees in the group chat","Delete unusual entries to normalize reports"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Complaint log pattern","prompt":"Several small short-dispense complaints appear over a month at the same bay. What will you do?","options":["Analyze the pattern, escalate for competent dispenser verification and communicate corrective follow-up","Ask the manager to review relevant records and arrange checks","Document the pattern and reinforce staff confirmation practices","Wait for a larger financial complaint","Treat complaints as isolated without analysis","Remove older complaints to reduce the count"],"marks":[100,80,60,40,20,0],"bank_topic":"Fuel theft and short dispensing complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"No small notes","prompt":"A rider pays with a large note and the cashier lacks exact change. What will you do?","options":["Explain the issue before finalizing, seek exact change or a mutually agreed authorized alternative and record the transaction","Ask the supervisor or another authorized cashier to assist","Offer to wait briefly while change is arranged","Suggest returning for the balance without documenting it","Round the balance down without consent","Keep the difference as an unofficial tip"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Change after departure","prompt":"A customer returns later saying PKR 100 of his balance was not returned. What will you do?","options":["Reconcile the receipt, till and available evidence and arrange an authorized resolution","Ask the manager to check the shift and contact the customer","Record the complaint and request relevant details","Assume the customer miscounted because he left","Pay personally before reviewing the till","Change the till total to match the complaint"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cash count disagreement","prompt":"A customer says he gave a larger banknote than the cashier recalls. What will you do?","options":["Calmly preserve evidence and reconcile the cash records with supervisor assistance","Ask the supervisor to verify available evidence while maintaining privacy","Record both accounts and explain the review","Ask the customer to return after shift end without logging","Accept the cashier\'s account as final","Alter the cash record to end the argument"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Tip confusion","prompt":"A customer leaves coins on the counter and later says he was waiting for the rest of his change. What will you do?","options":["Clarify consent and return any verified balance through authorized cash handling","Ask the cashier to reconcile the transaction and explain politely","Review the receipt and ask the supervisor for help","Assume all left coins are tips","Tell customers small balances are customary tips","Record the balance as a tip without consent"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Change in goods","prompt":"The cashier offers a sweet from Shop Stop instead of a small cash balance without asking. What will you do?","options":["Restore the proper balance or obtain explicit agreement to an authorized alternative before completing the transaction","Ask the supervisor to source exact change","Explain the shortage and ask the customer what permitted option he prefers","Offer goods of approximate value without checking the amount","Assume customers prefer goods to coins","Force the customer to take the item instead of change"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cashier shortage","prompt":"At shift end a cashier is short and suspects a customer received too much change. What will you do?","options":["Reconcile records and evidence, document the variance and follow authorized staff procedures","Ask the supervisor to check the transaction trail","Record the shortage and arrange review","Collect money from customers who paid earlier without evidence","Deduct the amount from another attendant","Create a false receipt to cover the shortage"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cash handover","prompt":"An outgoing cashier leaves incomplete change information for an unresolved complaint. What will you do?","options":["Arrange documented handover with ownership and verify the original transaction","Ask the manager to reconcile the pending amount before closeout","Record the reference and contact details for follow-up","Ask the customer to wait for the next day without documentation","Close the complaint because the shift has changed","Remove the pending amount from the records"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Rushed customer","prompt":"A customer departs quickly before collecting change and leaves no contact information. What will you do?","options":["Secure and document the verified unclaimed balance in accordance with authorized handling","Notify the supervisor and retain transaction reference","Keep the balance separate pending proper reconciliation","Leave it openly on the counter for the customer","Share the balance among staff","Classify the amount as additional sales"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cash and card balance","prompt":"A driver pays partly in cash and claims the remaining balance was charged twice by card. What will you do?","options":["Review both payment components and original authorization before resolving change or refund","Ask the manager to reconcile the mixed transaction","Record both references and explain the investigation","Return cash based solely on the driver\'s calculation","Ignore the claim because the card receipt printed","Alter payment method entries to balance the till"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer has damaged note","prompt":"A rider presents a damaged banknote and asks the attendant to accept it as full payment. What will you do?","options":["Use the authorized cash acceptance procedure, explain any restriction and offer legitimate payment options","Ask a supervisor to verify the note handling requirements","Request another acceptable payment method respectfully","Make an informal valuation of the note","Reject the customer rather than the questionable note","Pass the damaged note to another customer without disclosure"],"marks":[100,80,60,40,20,0],"bank_topic":"Short cash change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Expired product","prompt":"A customer finds a packaged item past its marked date on a Shop Stop shelf. What will you do?","options":["Remove affected items from sale, verify stock and offer authorized complaint resolution","Notify shop management and isolate the identified product","Apologize and arrange an alternative after inspection","Ask the customer to choose another product without checking the shelf","Discount expired stock to clear it","Change dates on packaging"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shelf price dispute","prompt":"A customer says the checkout price is higher than the shelf label for a snack. What will you do?","options":["Verify SKU, price records and applicable display requirements; resolve and correct the label transparently","Ask the shop supervisor to verify both prices","Explain that the discrepancy is being checked before charging","Use the scanner price without investigating","Claim all shelf labels are only estimates","Hide the disputed label"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cold drink complaint","prompt":"A customer buys a drink that is unexpectedly warm despite being taken from a cooler. What will you do?","options":["Verify cooler condition, acknowledge the issue and offer a suitable authorized remedy","Ask shop staff to provide a properly chilled alternative if available","Explain the cooling problem and offer a complaint channel","Suggest the customer chill the drink later","Insist the cooler is working without checking","Make an unsupported claim about safe storage"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Food quality","prompt":"A traveller says a ready-to-eat item smells unusual immediately after purchase. What will you do?","options":["Stop sale of the suspected item, preserve details and refer urgently for authorized food-quality review","Notify shop management and isolate the same batch pending assessment","Record the receipt and offer an authorized resolution","Suggest exchanging only this item without checking remaining stock","Tell the customer odor is normal without verification","Encourage consumption to prove the product is fine"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Receipt for shop sale","prompt":"A customer needs an itemized receipt but the combined billing record is incomplete. What will you do?","options":["Retrieve verified item records and provide approved documentation or follow-up","Ask the cashier\'s supervisor to review the sale","Give the customer the official complaint reference","Provide only the total without explaining alternatives","Ask the customer to invent item prices for reimbursement","Generate an unrelated receipt"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shop counter conduct","prompt":"A shop cashier ignores a customer asking a question while chatting with colleagues. What will you do?","options":["Acknowledge the customer, arrange prompt assistance and privately address the behavior","Ask another cashier to assist and notify the supervisor","Apologize and provide the information requested","Ask the customer to wait until the conversation ends","Defend the cashier because the shop is busy","Mock the customer for complaining"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Refund of damaged item","prompt":"A customer opens a packet at the outlet and discovers damaged contents. What will you do?","options":["Check the purchase and condition, preserve evidence and follow the authorized remedy","Ask shop management to inspect the product and batch","Record the complaint with receipt details","Refuse because the packet was opened without reviewing","Replace it and return the damaged item to the shelf","Blame the customer without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Out of stock promotion","prompt":"A advertised snack offer attracts customers but the shop has no stock. What will you do?","options":["Verify offer and availability, update misleading display and explain authorized alternatives","Ask the supervisor to confirm restock and remove obsolete advertising","Provide accurate current stock information","Leave signage until the next shift","Promise the offer without stock confirmation","Charge for an unavailable item"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Allergy question","prompt":"A customer asks whether a packaged food is safe for a family member with an allergy; staff are unsure. What will you do?","options":["Refer to verified ingredient and allergen information and avoid guaranteeing suitability","Ask the shop supervisor to check the packaging with the customer","Explain uncertainty and suggest a product whose information can be verified","Rely on staff\'s personal experience with the brand","Assume ingredients are unchanged from older packs","Guarantee it is safe without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shop complaint ownership","prompt":"A forecourt customer says the Shop Stop operator refused a valid complaint and the forecourt manager says it is separate. What will you do?","options":["Record the concern, coordinate with the responsible shop operator and provide a clear escalation path","Refer the issue to outlet management and give the customer a reference","Provide the shop operator\'s official contact","Tell the customer to approach the shop again alone","Decline involvement without helping locate the correct channel","Misrepresent who operates the shop"],"marks":[100,80,60,40,20,0],"bank_topic":"Shop Stop complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Tyre service estimate","prompt":"A driver says the tyre shop quoted one amount but demanded more after work started. What will you do?","options":["Verify the agreed scope and estimate, refer to the operator and resolve through transparent authorization","Ask the shop supervisor to compare the original and revised work","Explain the complaint process and document the amount disputed","Assume the additional work always justifies the cost","Tell the driver to pay first without review","Hide the original quotation"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wheel damage claim","prompt":"A customer reports a scratched wheel after tyre service and staff deny responsibility. What will you do?","options":["Preserve before/after evidence where available and arrange impartial review with the operator","Ask the service supervisor to document the allegation and inspect","Record the complaint and provide a follow-up route","Offer a discount without reviewing the claim","Automatically blame the age of the vehicle","Alter inspection photographs"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Car wash unattended property","prompt":"A driver says coins are missing after car wash service. What will you do?","options":["Secure evidence, document the claim and coordinate a fair review without accusing staff prematurely","Ask the wash supervisor to check relevant records and staff accounts","Give the customer a complaint reference","Dismiss the claim because the amount is small","Deduct the amount from a worker immediately","Publicly accuse the cleaner"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Incomplete wash","prompt":"A customer notices dirt remaining on the roof after paying for a full wash. What will you do?","options":["Compare the purchased service scope, inspect and arrange authorized rework or resolution","Ask the wash supervisor to verify the concern and offer an appropriate remedy","Record feedback and explain the scope clearly","Suggest the customer clean the remaining area himself","Insist the service was complete without checking","Charge a second full fee to correct the disputed work"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Water outage at wash","prompt":"A prepaid car wash customer is stranded after water supply stops mid-service. What will you do?","options":["Communicate promptly, verify the incomplete scope and arrange authorized rescheduling or remedy","Ask the operator to agree a documented alternative with the customer","Explain the outage and give a realistic update","Ask the customer to wait indefinitely","Claim the full service was delivered","Close the disputed order as completed"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Tyre recommendation conflict","prompt":"A tyre worker recommends a replacement without explaining the observed condition and the customer asks your advice. What will you do?","options":["Arrange competent assessment and a clear evidence-based explanation before the customer decides","Refer to the operator\'s qualified staff for a second review","Encourage the customer to seek verified technical advice","Assume the worker is correct because of experience","Recommend replacement solely to increase sales","Guarantee the existing tyre is safe without assessment"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Car wash queue conflict","prompt":"Cars waiting for wash services interfere with normal fueling traffic. What will you do?","options":["Coordinate the operator and forecourt staff to restore safe routes and orderly service","Ask the operator to pause new wash admissions until access is clear","Communicate waiting times and direct vehicles appropriately","Let customers queue wherever space appears","Prioritize wash customers over clear fuel-exit access","Use an emergency route as permanent wash waiting space"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Wash service price display","prompt":"A customer pays for premium wash but says the advertised inclusions differ from what was provided. What will you do?","options":["Verify advertised scope and delivered work, coordinate authorized correction and update inaccurate information","Ask the operator to review the offer and explain it clearly","Record the complaint and refer it to management","Assume the customer misunderstood the advertisement","Promise an unapproved extra service later","Remove the advertisement before examining the claim"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Tyre gauge complaint","prompt":"A driver questions the accuracy of a tyre pressure reading at the service bay. What will you do?","options":["Arrange verification by competent staff using appropriate approved equipment and vehicle information","Ask the service operator to review equipment and advise the customer","Record the concern and refer to an authorized service provider","Compare readings casually without checking equipment","Claim all gauges are equally accurate","Assure the vehicle is safe solely because one gauge reads normally"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Third-party operator dispute","prompt":"A customer complains about rude behavior at the outsourced tyre shop; the operator disputes outlet responsibility. What will you do?","options":["Coordinate with the operator, document the customer complaint and escalate under authorized oversight","Refer the issue to the outlet manager with a complaint reference","Provide the correct operator contact and offer help following up","Say the matter is entirely outside the outlet\'s concern","Tell the customer to confront the worker directly","Conceal the complaint to protect the operator relationship"],"marks":[100,80,60,40,20,0],"bank_topic":"Tyre shop and car wash","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Specification uncertainty","prompt":"A customer asks for an oil change but staff cannot confirm the model\'s required specification. What will you do?","options":["Verify the requirement from reliable vehicle information or competent technical support before service","Ask the customer to provide vehicle documentation and arrange a trained review","Explain uncertainty and offer to reschedule","Recommend a common oil without checking","Choose based only on engine size","Guarantee compatibility without evidence"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Unexpected additional work","prompt":"During an oil change a worker identifies another potential service need and wants to charge immediately. What will you do?","options":["Explain the finding, verify it with competent staff and obtain informed authorization before additional work","Ask the supervisor to provide a separate estimate","Complete only authorized work and document the recommendation","Discuss the additional work after completing it","Add the charge because the customer will benefit","Record a service not actually provided"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Oil quantity dispute","prompt":"A customer believes the technician used less lubricant than the quantity billed. What will you do?","options":["Reconcile verified vehicle requirements, service record and product used before resolving the complaint","Ask the service supervisor to inspect the records with the customer","Document the claim and arrange competent review","Assume the customer misunderstands package sizes","Offer a casual top-up without technical verification","Change the billed quantity without checking"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Leaking after service","prompt":"A driver notices fluid under the vehicle shortly after an oil change at the outlet. What will you do?","options":["Escalate promptly for safe competent assessment, document the service and avoid advising further operation without clearance","Ask the service supervisor to arrange authorized assistance","Collect the receipt and record the observation while seeking review","Suggest returning at the next scheduled service","Assume the fluid is unrelated without checking","Assure the driver it is safe to leave"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Used oil handling complaint","prompt":"A customer notices used oil collected in an overflowing area near the service bay. What will you do?","options":["Restrict exposure, escalate for authorized safe housekeeping and waste handling, then document corrective follow-up","Notify the service manager and arrange competent correction","Record the concern and communicate the action plan","Ask staff to tidy it after closing","Move the problem out of customer view without proper handling","Dispose of the oil in an unauthorized location"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Service reminder claim","prompt":"A technician promises a fixed replacement interval regardless of vehicle usage and specification. What will you do?","options":["Correct the statement using verified vehicle and product guidance; train the technician","Arrange technical support to explain an appropriate recommendation","Tell the customer intervals depend on verified requirements","Let the claim stand because it encourages repeat visits","Promise a guaranteed interval without supporting information","Invent a manufacturer recommendation"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Old part dispute","prompt":"A customer asks to see the replaced oil filter and staff cannot locate it. What will you do?","options":["Document the request, verify the service record and arrange a transparent authorized review","Ask the service supervisor to investigate part handling","Explain the available records and offer a follow-up","Assume the old part was discarded normally","Show a different filter as an illustration without clarifying","Present another customer\'s filter as the removed part"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Oil change price package","prompt":"A customer says he selected the basic package but was billed for premium service. What will you do?","options":["Review the confirmed order, actual products and authorization, then arrange correction if required","Ask a supervisor to reconcile the service and receipt","Record the dispute and explain the review process","Say premium is better value without addressing the order","Offer an undocumented discount","Change the order form after the customer objects"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Technician unavailable","prompt":"A trained technician is absent and a dealer wants another attendant to perform an oil change during rush hour. What will you do?","options":["Maintain competency requirements, explain delay and arrange authorized qualified service","Ask the operator to provide a verified trained substitute","Offer rescheduling or a suitable alternative","Ask the untrained worker to observe online instructions","Allow the service under informal peer guidance","Mark the untrained worker as qualified in records"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer own lubricant","prompt":"A customer brings lubricant purchased elsewhere and asks the outlet to use it in a paid oil change. What will you do?","options":["Verify the authorized service terms, suitability and product condition before agreeing to work","Refer to the service supervisor for a documented decision","Explain any authorized restrictions and available options","Agree based on the package appearance alone","Guarantee the outside product\'s quality without evidence","Use the product and bill it as outlet-supplied stock"],"marks":[100,80,60,40,20,0],"bank_topic":"Quick oil change","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Delayed supply","prompt":"A dealer says a delayed product delivery is causing lost sales and demands an immediate guaranteed arrival time. What will you do?","options":["Confirm dispatch status through authorized sources, explore lawful operational options and agree a realistic update schedule","Escalate to supply coordination and give the dealer a verified status","Record the issue and arrange a callback when details are available","Promise an arrival time based on the usual schedule","Blame logistics without checking facts","Invent a truck dispatch confirmation"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Conflicting directives","prompt":"A dealer receives different instructions from two company representatives about a display campaign. What will you do?","options":["Reconcile the instructions through the authorized owner, provide a confirmed written direction and preserve the dealer relationship","Escalate the discrepancy and clarify interim steps","Ask both representatives for written clarification","Tell the dealer to follow the latest message without verification","Allow the dealer to select whichever instruction is cheapest","Pretend both directives are identical"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Margin concern","prompt":"A dealer complains that a new operational expense is making the business unviable. What will you do?","options":["Listen, obtain relevant figures and escalate the documented commercial concern without promising unauthorized concessions","Ask the dealer to submit cost evidence and arrange management review","Explain the available commercial review process","Offer general reassurance without examining the cost","Promise a margin adjustment outside your authority","Advise hiding costs in customer charges"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Repeated equipment fault","prompt":"A dealer reports a dispenser fault was repaired twice but repeatedly returns, affecting customer trust. What will you do?","options":["Escalate the recurring issue with maintenance history, follow safe authorized controls and agree accountability for verification","Ask technical support to review the prior repairs and provide a plan","Record the latest failure and arrange a service visit","Request another routine repair without mentioning recurrence","Encourage operation until another complaint arrives","Mark the fault as fixed before confirmation"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Dealer service complaint","prompt":"A dealer says field staff ignore his calls after collecting reports and he is losing confidence. What will you do?","options":["Acknowledge the concern, clarify ownership and set a documented response and follow-up schedule","Escalate repeated unanswered requests to the responsible manager","Ask the dealer for references and provide the official contact channel","Apologize only and say staff are busy","Suggest the dealer stop raising complaints","Remove his complaint from the action tracker"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Digital terminal repair","prompt":"A dealer has repeatedly reported failed card terminals and asks to stop card services permanently. What will you do?","options":["Verify incident history, coordinate authorized support and discuss approved interim payment arrangements","Escalate repair urgency and communicate status to dealer and staff","Provide current approved options and log the recurring failure","Suggest an informal workaround before checking authorization","Tell customers all digital payments are unavailable indefinitely","Route company transactions through personal accounts"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Price change communication","prompt":"A dealer says price updates arrive late and staff received abuse from customers. What will you do?","options":["Review authorized communication timing, correct information channels and arrange a documented improvement","Ask management to verify the delay and brief outlet staff","Record the dealer complaint and provide confirmed price information","Tell the dealer to monitor social media earlier","Ask staff to guess effective dates","Backdate price records to make reporting appear compliant"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Outlet master error","prompt":"A dealer reports the company\'s outlet name or coordinates are incorrect in an employee-facing attendance app. What will you do?","options":["Verify authoritative outlet records, initiate a controlled correction and inform the dealer of the status","Ask the responsible team to confirm outlet details and correct the master","Collect supporting data and log the issue","Tell employees to enter a nearby outlet instead","Change the master using unverified coordinates","Delete visit records to hide the mismatch"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Stock discrepancy escalation","prompt":"A dealer contests a reported inventory variance and supplies an alternative calculation. What will you do?","options":["Review both calculations with verified units, timing and records before escalating the agreed discrepancy","Ask the relevant technical team to reconcile the measurements","Document the dealer\'s calculation and request missing inputs","Accept the system figure without review","Accept the dealer\'s figure without checking","Alter original measurements to remove the variance"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shop lease complaint","prompt":"A dealer says the third-party shop operator is failing service standards but contractual authority is unclear. What will you do?","options":["Document the observations, verify responsibilities and escalate through authorized contract and operational channels","Arrange a discussion with the responsible parties and preserve the complaint","Ask for evidence and provide management contact","Suggest immediate eviction without reviewing authority","Ignore the complaint because retail fuel sales are unaffected","Make an unsupported contractual promise"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Campaign staffing","prompt":"A dealer says customer care activity adds staff workload and wants support rather than another inspection. What will you do?","options":["Assess the operational constraint, agree priorities and raise reasonable support needs through management","Discuss scheduling options and record agreed actions","Explain campaign requirements and ask for specific challenges","Demand immediate additional staff without assessing feasibility","Promise reimbursement without authority","Tell staff to falsely report completed activities"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Inspection disagreement","prompt":"A dealer disputes an inspection finding and shows recent corrective-action photos. What will you do?","options":["Review the evidence objectively, verify current condition and correct the record through approved processes if justified","Ask the inspector and dealer to agree a recheck","Record the evidence and refer for review","Keep the original finding unchanged without considering evidence","Remove the finding solely because the dealer is upset","Delete historical inspection records"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Utility interruption","prompt":"A dealer asks to keep all equipment running during an electricity interruption using an unverified temporary arrangement. What will you do?","options":["Support service continuity only through approved competent arrangements and escalate the operational need","Ask technical staff to verify safe permitted alternatives","Communicate expected service limitations to customers","Let the dealer choose an arrangement without review","Prioritize sales over verification","Encourage bypassing site protections"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Unresolved complaint backlog","prompt":"A dealer complains that ten requests remain open with no indication of priority. What will you do?","options":["Create a verified prioritized list with owners, due dates and transparent status updates","Ask the relevant managers to confirm ownership and make a progress report","Acknowledge the backlog and request current details","Handle only the newest complaint","Mark old cases closed without resolving them","Delete the pending list and ask for fresh requests"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer event feedback","prompt":"A dealer argues that a customer survey unfairly penalizes the outlet for a temporary road closure. What will you do?","options":["Review the relevant context, document the limitation and assess feedback consistently rather than suppressing it","Ask management to consider verified contextual evidence","Discuss actionable feedback and explain the review channel","Discard all unfavorable comments from that day","Change survey scores after dealer pressure","Ask employees to submit fabricated positive surveys"],"marks":[100,80,60,40,20,0],"bank_topic":"Dealer operational complaints","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Missing overtime","prompt":"An attendant reports unpaid additional hours and asks an area representative to resolve it privately. What will you do?","options":["Record the concern confidentially, verify hours and route to the authorized employer or HR process","Ask the dealer or authorized manager to review records discreetly","Provide the correct grievance channel and follow-up reference","Tell the attendant to raise the issue after the next busy period","Promise direct payment from company funds without authority","Publicly discuss the employee\'s pay with customers"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Fatigue at shift end","prompt":"A cashier has worked longer than planned and is making mistakes, but customer demand is high. What will you do?","options":["Escalate staffing and fatigue concerns, arrange a safe handover and check affected records","Ask the supervisor for relief and monitor transaction quality","Reduce workload within authorized capacity and arrange coverage","Ask the cashier to continue until the queue ends without a review","Ignore the errors because staffing is difficult","Pressure the cashier to falsify rest records"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Heat complaint","prompt":"An attendant reports dizziness during hot weather and is worried about losing wages if he leaves the forecourt. What will you do?","options":["Prioritize the employee\'s welfare, obtain appropriate assistance and escalate staffing and welfare concerns","Ask the supervisor to relieve the employee and arrange appropriate support","Document the concern and arrange suitable coverage","Tell the employee to wait until the shift ends","Assume the employee is avoiding work","Threaten wage deduction for reporting symptoms"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Training request","prompt":"A new worker repeatedly struggles with digital payments and asks for more training. What will you do?","options":["Arrange supervised competency-based training and protect customers from unverified transactions","Pair the worker with a trained colleague and document coaching","Ask management for the approved training material","Tell the worker to learn through trial and error","Assign the worker alone to peak transactions","Record training as completed without delivery"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Harassment complaint","prompt":"An outlet worker privately reports repeated inappropriate remarks from a supervisor. What will you do?","options":["Protect confidentiality, document the concern and refer through the authorized grievance process without retaliation","Arrange a safe reporting channel and request authorized investigation","Listen and offer information on available reporting mechanisms","Ask the worker to confront the supervisor alone","Dismiss the concern as workplace humor","Share the complaint publicly with colleagues"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"PPE availability","prompt":"A worker says required protective equipment is worn out; the dealer tells him to manage until new stock arrives. What will you do?","options":["Escalate the deficit and maintain authorized safe work requirements while arranging appropriate replacement","Ask the supervisor to verify the shortage and allocate suitable available equipment","Document the issue and request an urgent replacement","Tell the worker to perform only a quick task without suitable protection","Blame the worker for the condition without review","Mark protective equipment as supplied when it is not"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Cash shortage accusation","prompt":"An attendant is accused of stealing cash after a handover without a documented count. What will you do?","options":["Preserve relevant evidence, conduct an impartial reconciliation and protect the employee from premature accusation","Ask management to review both shifts and transaction records","Document the disputed handover and seek the authorized process","Ask the employee to repay temporarily before investigating","Announce guilt to other staff","Alter records to support the accusation"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Staff toilet access","prompt":"A staff member complains that the designated toilet is locked during long shifts. What will you do?","options":["Verify the welfare concern, arrange appropriate access and clarify responsibility for the facility","Ask the manager to address access and report progress","Record the complaint and check available alternatives","Tell the employee to use the facility only after the shift","Dismiss the complaint because customers have priority","Retaliate against the worker for raising it"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Shift roster fairness","prompt":"Two workers claim the same colleague always receives preferred shifts without transparent criteria. What will you do?","options":["Review roster constraints and records, facilitate fair discussion and escalate policy questions appropriately","Ask the supervisor to explain the allocation and review consistency","Record both concerns and request a management review","Change the roster to satisfy the loudest complainant","Distribute favored shifts based on personal relationships","Publish employees\' private reasons for requesting shifts"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"New employee name error","prompt":"A worker\'s name is wrong on an attendance or roster record and he fears penalties. What will you do?","options":["Verify identity through authorized records and initiate correction without exposing unnecessary personal details","Ask the responsible administrator to review the entry and notify the worker","Document the discrepancy and provide the proper correction route","Tell the worker to use the misspelled name indefinitely","Ask another worker to submit on his behalf","Delete the attendance history without authorization"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Emergency leave request","prompt":"A staff member requests urgent family leave during the busiest period and the roster has no spare coverage. What will you do?","options":["Discuss the need privately, arrange authorized relief and escalate the leave decision sensitively","Ask the manager to identify coverage and verify the leave process","Record the request and communicate a prompt decision path","Ask the employee to wait until demand drops without reviewing urgency","Demand private family evidence publicly","Threaten dismissal for requesting leave"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Customer aggression","prompt":"An attendant reports a threatening customer and colleagues want to argue with the person as a group. What will you do?","options":["Prioritize staff and customer safety, involve authorized site or emergency support as appropriate and document the concern","Ask the supervisor to de-escalate and separate affected staff safely","Arrange support and preserve relevant evidence","Tell attendants to resolve the dispute themselves","Encourage a verbal confrontation","Direct workers to retaliate against the customer"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Performance feedback","prompt":"A dealer wants weak survey scores announced by attendant name at a public shift meeting. What will you do?","options":["Share necessary feedback respectfully, protect individual dignity and arrange private coaching using verified evidence","Discuss team trends publicly and individual issues privately","Ask management to review the survey and training needs","Read names without discussing scores","Use public embarrassment as a motivation tool","Invent poor scores for staff who disagree"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Unauthorized deductions","prompt":"A group of workers says small cash disputes are routinely deducted from wages without checking individual cases. What will you do?","options":["Document the concern, verify records through the authorized employment process and avoid retaliation","Refer the group to the relevant grievance channel and request review","Ask the dealer to explain the documented deduction process","Treat the practice as normal without verification","Tell workers to stop discussing deductions","Collect further deductions without assessing the allegations"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"},{"title":"Worker improvement suggestion","prompt":"An attendant suggests a better lane arrangement but the supervisor refuses to consider it because he is junior. What will you do?","options":["Acknowledge the idea, assess it against safe operating controls and give documented feedback","Arrange a supervised review with the staff member and manager","Invite the employee to submit the suggestion through the improvement channel","Thank the worker without considering the idea","Reject all suggestions from junior staff","Implement the layout immediately without safety assessment"],"marks":[100,80,60,40,20,0],"bank_topic":"Outlet staff workplace issues","bank_source":"CCD Pakistan curated test bank V4.3.1"}]')

def question_key(content):
    # Mirrors the existing SQL duplicate check for these English prompts.
    return content['prompt'].strip().lower()

def import_ready_bank(approve, progress=None):
    items=ready_made_bank()
    if not isinstance(items,list) or len(items)!=200:
        raise ValueError('Built-in bank must contain 200 questions.')
    totals={topic:0 for topic,_ in TOPICS}
    for q in items:
        validate_ai_draft(q)
        topic=q.get('bank_topic')
        if topic not in totals: raise ValueError('Unknown bank topic')
        totals[topic]+=1
    if totals!=dict(TOPICS) or len({question_key(q) for q in items})!=200:
        raise ValueError('Built-in bank validation failed.')
    inserted=skipped=0
    # The existing RPC saves each batch transactionally and skips exact duplicates.
    # If a network request fails, previously committed batches remain safe.
    for offset in range(0,len(items),20):
        result=save_question_batch(items[offset:offset+20],approve)
        inserted+=result['inserted']; skipped+=result['skipped']
        if progress:
            progress(min(1,(offset+20)/len(items)),text=f'{inserted} saved • {skipped} already present')
    bank=competition_rpc('ccd_admin_bank_list',{})
    # A re-import with approval can promote earlier matching built-in drafts,
    # without approving unrelated drafts or a question with different scoring.
    promoted=0
    if approve:
        expected={question_key(q):q for q in items}
        draft_ids=[r['id'] for r in bank['cs'] if not r['approved']
                   and r['content'].get('bank_source')=='CCD Pakistan curated test bank V4.3.1'
                   and expected.get(question_key(r['content']))==r['content']]
        if draft_ids:
            promoted=competition_rpc('ccd_admin_approve_questions_v431',{'p_ids':draft_ids})
            bank=competition_rpc('ccd_admin_bank_list',{})
    keys={question_key(q) for q in items}
    present={question_key(r['content']) for r in bank['cs'] if question_key(r['content']) in keys}
    approved={question_key(r['content']) for r in bank['cs']
              if r['approved'] and question_key(r['content']) in keys}
    return {'inserted':inserted,'skipped':skipped,'promoted':promoted,
            'present':len(present),'approved':len(approved)}

def question_import(bank):
    with st.expander('Option B — Import the built-in 200-question bank (no Gemini required)',expanded=True):
        keys={question_key(q) for q in ready_made_bank()}
        present={question_key(r['content']) for r in bank['cs'] if question_key(r['content']) in keys}
        approved={question_key(r['content']) for r in bank['cs'] if r['approved'] and question_key(r['content']) in keys}
        st.write(f'Built-in questions present: **{len(present)} / 200**')
        st.write(f'Built-in questions approved for TEST: **{len(approved)} / 200**')
        st.caption('The 200 questions are included in this admin build. No JSON upload, Gemini key or quota is needed. Existing questions and scores are retained.')
        message=st.session_state.pop('ccd_ready_import_result',None)
        if message:
            if message.get('error'): st.warning(message['error'])
            else:
                st.success(f"Import finished: {message['inserted']} new, {message['skipped']} already present, {message['promoted']} earlier drafts approved. Database verified: {message['present']}/200 present, {message['approved']}/200 approved for TEST.")
        approve=st.checkbox('Approve imported questions for TEST allocation only',key='import_approve')
        if st.button('Import ready-made 200 questions',type='primary',key='ccd_builtin_import'):
            try:
                bar=st.progress(0,text='Importing built-in question bank...')
                result=import_ready_bank(approve,bar.progress)
                st.session_state['ccd_ready_import_result']=result
            except Exception as exc:
                st.session_state['ccd_ready_import_result']={'error':'Import stopped: '+str(exc)+'. Previously saved batches are retained. Retry after resolving the error.'}
            st.rerun()
        drafts=[r['id'] for r in bank['cs'] if not r['approved'] and r['content'].get('bank_topic') in dict(TOPICS)]
        if drafts:
            st.info(f'{len(drafts)} tagged question drafts are awaiting approval.')
            confirmed=st.checkbox('I have checked representative cases and scoring, and authorize bulk TEST approval',key='approve_bank_confirm')
            if st.button('Approve all tagged question drafts for TEST',disabled=not confirmed):
                try:
                    result=competition_rpc('ccd_admin_approve_questions_v431',{'p_ids':drafts})
                    st.session_state['ccd_bulk_approval_result']=f'{result} questions approved for TEST.'
                except Exception as exc:
                    st.session_state['ccd_bulk_approval_result']='Approval stopped: '+str(exc)
                st.rerun()
        approval_message=st.session_state.pop('ccd_bulk_approval_result',None)
        if approval_message:
            if approval_message.startswith('Approval stopped:'): st.warning(approval_message)
            else: st.success(approval_message)
        if st.button('Refresh question counts',key='refresh_ready'): st.rerun()

def bulk_tools(bank):
    with st.expander('Option A — AI generate & save Pakistan-specific question bank',expanded=True):
        targets=dict(TOPICS)
        existing=[x['content'] for x in bank['cs']]
        def counts(): return {t:sum(x.get('bank_topic')==t for x in existing) for t in targets}
        def completed(): return sum(min(counts()[t],v) for t,v in TOPICS)
        st.write(f'{completed()} / 200 topic slots filled')
        st.dataframe([{'Topic':t,'Saved':counts()[t],'Target':v} for t,v in TOPICS],hide_index=True)
        st.caption('Uses 5 → 3 → 1 adaptive batches, current available Gemini models, and incremental saves. Each run is time-bounded; resume until all targets are filled. Existing questions are not regenerated.')
        auto=st.checkbox('Automatically approve newly generated questions for TEST allocation',key='ai_approve')
        if st.button('Generate / Resume Question Bank (200)',type='primary',disabled=completed()>=200):
            progress=st.progress(completed()/200); status=st.empty()
            deadline=time.monotonic()+240; added=0; stop=False
            try:
                for topic,target in TOPICS:
                    while counts()[topic]<target:
                        if deadline-time.monotonic()<25:
                            stop=True; break
                        remaining=target-counts()[topic]
                        status.write(f'{topic}: {counts()[topic]}/{target} • {added} saved this run')
                        # Limit prompt growth; exact duplicate checks on the server cover the full bank.
                        prior=[x['prompt'][:180] for x in existing if x.get('bank_topic')==topic][-12:]
                        def prompt(n):
                            return f'Generate exactly {n} distinct concise English case-study questions for Pakistani PSO modern petrol stations on {topic}. Include customers, dealers and staff where relevant. Realistic local context and difficult judgment trade-offs. No invented PSO rules, prices, compensation or card procedures. Prioritize safe verification, respect, evidence, privacy and escalation. End each prompt with What will you do? Return only a JSON array with title,prompt,options (six distinct plausible responses ordered best to worst, each at most 35 words),marks exactly [100,80,60,40,20,0]. Avoid these existing scenarios: '+json.dumps(prior)
                        items=gemini_draft(prompt,batch=True,sizes=[min(remaining,n) for n in (5,3,1)],deadline=deadline)
                        for item in items: item['bank_topic']=topic
                        result=save_question_batch(items,auto)
                        inserted=result['inserted']; added+=inserted
                        # Server returns the actual rows inserted, not duplicates.
                        existing.extend(result['saved'])
                        progress.progress(completed()/200)
                        if not inserted: raise GeminiUnavailable('No new distinct questions in this batch. Resume later.')
                    if stop: break
            except GeminiUnavailable as exc: st.warning(str(exc))
            except Exception as exc: st.warning('Generation stopped safely: '+str(exc))
            status.write(f'{added} new questions saved this run.')
            if completed()>=200: st.success('All 200 topic targets filled.')
            else: st.info(f'{completed()}/200 topic slots filled. Press Generate / Resume again after refreshing, or use Option B without AI.')
        if st.button('Rediscover Gemini models',key='rediscover_models'):
            st.session_state.pop('ccd_model_cache',None)
            st.session_state.pop('ccd_model_cooldown',None)
            st.rerun()
    question_import(bank)
    hse_discovery(bank)
    hse_bulk_upload(bank)
    hse_review_batches(bank)

# V4.4: real photographs only. Discovery runs exclusively on administrator request.
HSE_CATEGORIES=['Mechanical','Electrical','Fire and explosion','Trip / fall','Housekeeping','Emergency access','Environmental','Other']
COMMONS_API='https://commons.wikimedia.org/w/api.php'
COMMONS_HEADERS={'User-Agent':'CCD-HSE-Intelligence/4.4.2 (https://github.com/syedkashan-ops/CCD-Admin-Dashboard; administrator training photo discovery)'}
# Search for unsafe CONDITIONS, not just equipment names. Category discovery
# uses Commons' category index and does not depend on full-text search.
HSE_SEARCH_PACKS={
    'All HSE hazards':[
        ('text','unsafe electrical installation workshop'),('text','oil spill workshop floor'),
        ('text','unsafe scaffolding construction'),('category','Improper electrical wiring'),
        ('text','cluttered workshop safety hazards'),('text','blocked emergency exit'),
        ('text','fuel station spill'),('category','Tangled cables'),
        ('text','unprotected machine workshop'),('text','unsafe gas cylinder storage'),
        ('text','damaged electrical enclosure'),('text','unsafe ladder work'),
        ('text','exposed electrical wiring distribution board'),('text','fuel tanker spill'),
        ('text','obstructed fire extinguisher'),('category','Improper earthing'),
        ('text','trip hazard workshop floor'),('text','damaged electrical cable'),
        ('text','unsafe storage chemicals containers'),('text','maintenance work site hazards'),
    ],
    'Electrical / DB / generator rooms':[
        ('category','Improper electrical wiring'),('text','unsafe electrical installation workshop'),
        ('text','exposed electrical wiring distribution board'),('category','Tangled cables'),
        ('text','damaged electrical enclosure'),('category','Improper earthing'),
        ('text','cable clutter electrical room'),('text','electrical panel exposed wires'),
        ('text','generator room unsafe wiring'),('text','damaged cable industrial workplace'),
    ],
    'Forecourt, tanker and fuel handling':[
        ('text','fuel station spill'),('text','petrol station fuel leak'),
        ('text','fuel tanker spill'),('text','oil spill workshop floor'),
        ('text','unsafe fuel storage drums'),('text','unsafe gas cylinder storage'),
        ('text','fuel delivery area damaged equipment'),('text','petrol station damaged dispenser'),
    ],
    'Workshop and maintenance':[
        ('text','cluttered workshop safety hazards'),('text','oil spill workshop floor'),
        ('text','unprotected machine workshop'),('text','trip hazard workshop floor'),
        ('text','damaged electrical cable'),('text','unsafe workplace tools'),
        ('text','unsafe storage chemicals containers'),('text','maintenance work site hazards'),
    ],
    'Fire safety, housekeeping and access':[
        ('text','blocked emergency exit'),('text','obstructed fire extinguisher'),
        ('text','unsafe gas cylinder storage'),('text','obstructed walkway workplace'),
        ('text','cluttered workshop safety hazards'),('text','unsafe storage chemical drums'),
        ('text','oil spill workshop floor'),('category','Tangled cables'),
    ],
    'Scaffolding and work at height':[
        ('text','unsafe scaffolding construction'),('text','unsafe ladder work'),
        ('text','unguarded opening construction site'),('text','damaged scaffolding'),
        ('text','unsafe construction workplace'),('text','unprotected edge construction'),
        ('text','unsafe temporary electrical wiring construction'),('text','construction site debris trip hazard'),
    ],
}
HSE_HAZARD_WORDS=re.compile(r'\b(unsafe|hazards?|danger(?:ous)?|exposed|damaged|improper|unprotected|unguarded|blocked|obstructed|clutter(?:ed)?|tangled|overload(?:ed)?|spill(?:age)?|leak(?:ing)?|broken|frayed|debris)\b',re.I)
HSE_WIDE_SCENE_WORDS=re.compile(r'\b(workshop|workplace|forecourt|industrial|maintenance|room|site|storage|tanker|station|construction)\b',re.I)
HSE_LOW_SCENE_WORDS=re.compile(r'\b(diagram|pictogram|poster|icon|symbol|illustration|logo|signage|warning sign|close.?up)\b',re.I)

def hse_metadata_priority(title,description='',categories=''):
    text=' '.join((title,description,categories))
    # Ranking only. AI still independently confirms each hazard from the pixels.
    return min(8,len(set(m.group(0).lower() for m in HSE_HAZARD_WORDS.finditer(text)))*2)+min(4,len(set(m.group(0).lower() for m in HSE_WIDE_SCENE_WORDS.finditer(text))))-(5 if HSE_LOW_SCENE_WORDS.search(title) else 0)
HSE_BRANDS=re.compile(r'\b(shell|caltex|chevron|totalenergies|total\s+parco|parco|hascol|go\s+petroleum|attock\s+petroleum|apl\s+fuel|wafi\s+energy|arco|esso|exxon|mobil|texaco|bp\b|puma\s+energy|petronas|eni\b|gulf)\b',re.I)

def hse_text(value):
    from html.parser import HTMLParser
    class Text(HTMLParser):
        def __init__(self): super().__init__(convert_charrefs=True); self.parts=[]
        def handle_data(self,data): self.parts.append(data)
    p=Text(); p.feed(str(value or ''))
    return ' '.join(' '.join(p.parts).split())

def parse_commons_candidate(page):
    from urllib.parse import urlsplit
    iid=(page.get('imageinfo') or [{}])[0]
    if iid.get('mime') not in ('image/jpeg','image/png','image/webp') or iid.get('mediatype') not in (None,'BITMAP'):
        return None
    if int(iid.get('width') or 0)<600 or int(iid.get('height') or 0)<400: return None
    pageid=page.get('pageid')
    if type(pageid) is not int or pageid<=0: return None
    meta=iid.get('extmetadata',{})
    def val(k): return hse_text((meta.get(k) or {}).get('value',''))
    lic=val('LicenseShortName'); url=val('LicenseUrl')
    author=val('Artist'); title=val('ObjectName') or hse_text(page.get('title','')).removeprefix('File:')
    attribution=val('Attribution')
    restrictions=val('Restrictions')
    # Only known licenses; NC/ND, unknown and rights-restricted images are not imported.
    m=re.fullmatch(r'CC BY(-SA)? (2\.0|2\.5|3\.0|4\.0)',lic,re.I)
    if m:
        kind='by-sa' if m.group(1) else 'by'
        license_url=f'https://creativecommons.org/licenses/{kind}/{m.group(2)}/'
        if not author or url.rstrip('/').replace('http://','https://')!=license_url.rstrip('/'): return None
    elif lic.casefold() in ('cc0','cc0 1.0'):
        license_url='https://creativecommons.org/publicdomain/zero/1.0/'
    elif lic.casefold() in ('public domain','public domain mark','pdm'):
        license_url='https://creativecommons.org/publicdomain/mark/1.0/'
    else: return None
    if restrictions and restrictions.casefold() not in ('none','no restrictions','no known restrictions'): return None
    if not title or len(title)>180 or len(author)>180 or len(attribution)>240: return None
    metadata=' '.join([title,hse_text(page.get('title','')),val('ImageDescription'),val('Categories'),author,attribution])
    if HSE_BRANDS.search(metadata): return None
    thumb=iid.get('thumburl') or iid.get('url')
    parts=urlsplit(thumb or '')
    if parts.scheme!='https' or parts.hostname!='upload.wikimedia.org' or parts.port not in (None,443) or parts.username or parts.password or not parts.path.startswith('/wikipedia/commons/'): return None
    return {'asset':'commons:'+str(pageid),'title':title,'author':author or 'Not specified (see source)',
        'attribution':attribution,'license':lic,'license_url':license_url,'source_url':f'https://commons.wikimedia.org/?curid={pageid}','thumb':thumb,
        'priority':hse_metadata_priority(title,val('ImageDescription'),val('Categories'))}

def hse_search_json(url,params,provider):
    # Bounded retry for temporary gateway or maxlag errors, not permanent request errors.
    for attempt in range(2):
        try:
            r=requests.get(url,headers=COMMONS_HEADERS,params=params,timeout=(5,12),allow_redirects=False)
            if r.status_code in (429,502,503,504) and attempt==0:
                try: delay=float(r.headers.get('Retry-After',2))
                except (TypeError,ValueError): delay=2
                if delay>5: raise RuntimeError(f'{provider} rate-limited (HTTP {r.status_code}); retry later')
                time.sleep(max(1,delay));continue
            if not r.ok: raise RuntimeError(f'{provider} search HTTP {r.status_code}')
            data=r.json()
            if not isinstance(data,dict): raise RuntimeError(f'{provider} returned an invalid response')
            if data.get('error'):
                err=data['error']; code=str(err.get('code','unknown') if isinstance(err,dict) else 'unknown')
                code=re.sub(r'[^A-Za-z0-9_-]','',code)[:60] or 'unknown'
                if code=='maxlag' and attempt==0: time.sleep(2);continue
                raise RuntimeError(f'{provider} API error: {code}')
            return data
        except requests.RequestException:
            if attempt==0: time.sleep(1);continue
            raise RuntimeError(f'{provider} connection/timeout') from None
    raise RuntimeError(f'{provider} temporarily unavailable')

def commons_parse_pages(page):
    candidates=[]
    for row in page.get('query',{}).get('pages',[]):
        try: c=parse_commons_candidate(row)
        except (ValueError,TypeError,AttributeError): c=None
        if c: candidates.append(c)
    return candidates

def commons_candidates(query,continuation=None):
    params={'action':'query','generator':'search','gsrsearch':query,'gsrnamespace':6,'gsrlimit':12,'prop':'imageinfo',
        'iiprop':'url|size|mime|mediatype|extmetadata','iiurlwidth':1280,'format':'json','formatversion':2,'maxlag':5}
    if continuation: params.update(continuation)
    page=hse_search_json(COMMONS_API,params,'Wikimedia Commons')
    return commons_parse_pages(page),page.get('continue')

def commons_category_candidates(category,continuation=None):
    params={'action':'query','generator':'categorymembers','gcmtitle':'Category:'+category,
        'gcmnamespace':6,'gcmtype':'file','gcmlimit':12,'prop':'imageinfo',
        'iiprop':'url|size|mime|mediatype|extmetadata','iiurlwidth':1280,
        'format':'json','formatversion':2,'maxlag':5}
    if continuation: params.update(continuation)
    page=hse_search_json(COMMONS_API,params,'Commons category')
    return commons_parse_pages(page),page.get('continue')

def hse_next_searches(state,pack,custom=''):
    if custom:
        return [('text',custom)]
    topics=HSE_SEARCH_PACKS[pack]
    cursors=state.setdefault('pack_cursors',{})
    pos=cursors.get(pack,0)
    batch=[topics[(pos+i)%len(topics)] for i in range(min(4,len(topics)))]
    cursors[pack]=(pos+len(batch))%len(topics)
    return batch

def hse_order_candidates(queue):
    return sorted(queue.values(),key=lambda c:-c.get('priority',0))

def openverse_commons_ref(row):
    # Openverse is an independent discovery index. Resolve its Commons file to the
    # exact Commons page ID and authoritative licence, preserving V4.4 database identity.
    from urllib.parse import urlsplit,unquote,parse_qs
    u=urlsplit(row.get('foreign_landing_url') or '')
    if u.scheme not in ('https','http') or u.hostname!='commons.wikimedia.org' or u.username or u.password or u.port not in (None,80,443):
        return None
    if row.get('license') not in ('by','by-sa','cc0','pdm'): return None
    if HSE_BRANDS.search(' '.join(hse_text(row.get(k)) for k in ('title','creator','description','attribution'))): return None
    q=parse_qs(u.query)
    curid=(q.get('curid') or [''])[0]
    if re.fullmatch(r'[1-9][0-9]{0,19}',curid): return 'id',curid
    title=unquote(u.path.removeprefix('/wiki/')) if u.path.startswith('/wiki/') else (q.get('title') or [''])[0]
    if title.startswith('File:') and 5<len(title)<=400 and '|' not in title: return 'title',title
    return None

def openverse_candidates(query,page_number=1):
    page=hse_search_json('https://api.openverse.org/v1/images/',
        {'q':query,'page_size':20,'page':page_number,'source':'wikimedia',
         'license':'by,by-sa,cc0,pdm','mature':'false'},'Openverse')
    refs=[]
    for row in page.get('results') or []:
        try: ref=openverse_commons_ref(row)
        except (ValueError,AttributeError,TypeError): ref=None
        if ref and ref not in refs: refs.append(ref)
    candidates=[]
    for kind,param in (('id','pageids'),('title','titles')):
        values=[v for k,v in refs if k==kind]
        if values:
            data=hse_search_json(COMMONS_API,{'action':'query',param:'|'.join(values),'redirects':1,'prop':'imageinfo',
                'iiprop':'url|size|mime|mediatype|extmetadata','iiurlwidth':1280,
                'format':'json','formatversion':2,'maxlag':5},'Commons source verification')
            for c in commons_parse_pages(data):
                c['discovery']='Openverse';candidates.append(c)
    return candidates,(page_number+1 if page.get('results') else 1)

def download_commons(candidate):
    from urllib.parse import urlsplit
    u=urlsplit(candidate['thumb'])
    if u.scheme!='https' or u.hostname!='upload.wikimedia.org' or u.port not in (None,443) or u.username or u.password or not u.path.startswith('/wikipedia/commons/'):
        raise ValueError('Invalid Wikimedia image host')
    # Restrict outbound downloads to allowlisted Commons host; no redirects or user URLs.
    with requests.get(candidate['thumb'],headers=COMMONS_HEADERS,timeout=(7,20),stream=True,allow_redirects=False) as r:
        if r.status_code in (400,404,410): raise ValueError(f'Photo no longer available (HTTP {r.status_code})')
        if r.status_code!=200: raise RuntimeError(f'Photograph download HTTP {r.status_code}')
        if not r.headers.get('Content-Type','').split(';')[0].lower() in ('image/jpeg','image/png','image/webp'):
            raise ValueError('Unsupported photo response')
        if int(r.headers.get('Content-Length') or 0)>10*1024*1024: raise ValueError('Photo too large')
        data=bytearray()
        for chunk in r.iter_content(65536):
            data.extend(chunk)
            if len(data)>10*1024*1024: raise ValueError('Photo too large')
        return bytes(data)

def hse_prepare_image(raw, attribution=None):
    from PIL import Image,ImageOps,ImageDraw,ImageFont
    im=Image.open(BytesIO(raw))
    if im.width*im.height>30_000_000 or im.width<600 or im.height<400:
        raise ValueError('Unsupported photo dimensions (minimum 600 × 400, maximum 30 megapixels)')
    if im.format not in ('JPEG','PNG','WEBP'): raise ValueError('Only JPEG, PNG or WebP photos supported')
    if getattr(im,'n_frames',1)!=1: raise ValueError('Animated images are not accepted')
    im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((1280,1280))
    # Rights credits are embedded before AI mapping, so the employee sees them too.
    if attribution:
        credit=[f"{attribution['title']} — {attribution['author']}",attribution.get('attribution',''),
            f"{attribution['license']} • {attribution['license_url']}",
            attribution['source_url']+' • Resized; credit strip added']
        try: font=ImageFont.truetype('DejaVuSans.ttf',max(14,round(im.width/55)))
        except OSError: font=ImageFont.load_default()
        probe=ImageDraw.Draw(im); lines=[]
        for line in credit:
            if not line: continue
            words=line.split(); current=''
            for word in words:
                trial=(current+' '+word).strip()
                if probe.textlength(trial,font=font)>im.width-22 and current: lines.append(current);current=word
                else: current=trial
            if current: lines.append(current)
        line_h=max(18,round(im.width/55)+6)
        footer_h=14+line_h*len(lines)
        if footer_h>im.height*.55: raise ValueError('Credit text too long for a readable photograph')
        canvas=Image.new('RGB',(im.width,im.height+footer_h),'white')
        canvas.paste(im,(0,0)); d=ImageDraw.Draw(canvas)
        for i,line in enumerate(lines): d.text((9,im.height+7+i*line_h),line,fill='black',font=font)
        photo_fraction=im.height/canvas.height
        im=canvas
    else: photo_fraction=1.0
    buf=BytesIO(); im.save(buf,format='JPEG',quality=85,optimize=True)
    data='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
    if len(data)>2000000: raise ValueError('Prepared scene exceeds the database image limit')
    return data,photo_fraction

# Photo screening uses its own fallback state and format. Customer-service generation is unchanged.
HSE_SCREEN_SCHEMA = {
    'type':'OBJECT',
    'properties':{
        'real_photo':{'type':'BOOLEAN'},'relevant_scene':{'type':'BOOLEAN'},
        'privacy_ok':{'type':'BOOLEAN'},
        'branding':{'type':'STRING','enum':['unbranded','PSO','competitor','uncertain']},
        'hazards':{'type':'ARRAY','maxItems':10,'items':{
            'type':'OBJECT','properties':{
                **{k:{'type':'INTEGER','minimum':0,'maximum':1000} for k in ('xmin','ymin','xmax','ymax')},
                'description':{'type':'STRING'},'category':{'type':'STRING','enum':HSE_CATEGORIES},
                'action':{'type':'STRING'}},
            'required':['xmin','ymin','xmax','ymax','description','category','action']}}
    },'required':['real_photo','relevant_scene','privacy_ok','branding','hazards']
}

def validate_hse_screen(obj):
    if not isinstance(obj,dict) or any(type(obj.get(k)) is not bool for k in ('real_photo','relevant_scene','privacy_ok')) or obj.get('branding') not in ('unbranded','PSO','competitor','uncertain'):
        raise ValueError('Missing or invalid photo screening fields')
    rows=obj.get('hazards')
    if not isinstance(rows,list) or len(rows)>10: raise ValueError('Missing or invalid hazard list')
    hazards=[]
    for row in rows:
        if not isinstance(row,dict): raise ValueError('Hazard must be a named object')
        edges=[row.get(k) for k in ('xmin','ymin','xmax','ymax')]
        if not all(type(x) is int and 0<=x<=1000 for x in edges):
            raise ValueError('Hazard coordinates must be integers between 0 and 1000')
        hazards.append([*(x/1000 for x in edges),row.get('description'),row.get('category'),row.get('action')])
    validate_ai_draft(hazards,True)
    return {**obj,'hazards':hazards}

class HSEPhotoBlocked(ValueError):
    pass

def parse_hse_response(body):
    if not isinstance(body,dict): raise ValueError('Invalid response envelope')
    blocked=(body.get('promptFeedback') or {}).get('blockReason')
    if blocked and blocked!='BLOCK_REASON_UNSPECIFIED':
        raise HSEPhotoBlocked('Photo was blocked by provider safety/privacy screening')
    candidates=body.get('candidates') or []
    if not candidates: raise ValueError('No response candidate')
    candidate=candidates[0]
    finish=candidate.get('finishReason','UNSPECIFIED')
    if finish in ('SAFETY','IMAGE_SAFETY','PROHIBITED_CONTENT','IMAGE_PROHIBITED_CONTENT','SPII','BLOCKLIST'):
        raise HSEPhotoBlocked('Photo was blocked by provider safety/privacy screening')
    if finish!='STOP': raise ValueError('finishReason='+str(finish)[:50])
    parts=(candidate.get('content') or {}).get('parts') or []
    raw=''.join(p.get('text','') for p in parts if isinstance(p,dict) and not p.get('thought')).strip()
    if not raw: raise ValueError('Empty final output')
    # Strict parse, permitting one complete Markdown code fence. Never salvage truncated JSON.
    if raw.startswith('```'):
        m=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',raw,re.I|re.S)
        if not m: raise ValueError('Incomplete JSON fence')
        raw=m.group(1)
    try: obj=json.loads(raw)
    except (ValueError,RecursionError): raise ValueError('Malformed JSON') from None
    return validate_hse_screen(obj)

def hse_gemini_screen(prompt,image,deadline=None,alternate_model=False):
    key=str(st.secrets.get('GEMINI_API_KEY','')).strip()
    if not key: raise GeminiUnavailable('Add GEMINI_API_KEY to Streamlit Secrets first.')
    deadline=deadline or time.monotonic()+210
    # Use only discovered Flash models. 2.5 returned 404 for this project; avoid it for photos.
    models=[m for m in gemini_models() if 'flash' in m and not m.startswith('gemini-2.5')]
    if not models: raise GeminiUnavailable('No newer compatible Flash models discovered for photo analysis.')
    last=st.session_state.get('hse_last_model')
    lite=[m for m in models if 'lite' in m]
    full=[m for m in models if 'lite' not in m]
    ordered=[]
    if last in models: ordered.append(last)
    # Alternate Lite and standard Flash, rather than trying only Lite models.
    for i in range(max(len(lite),len(full))):
        for family in (lite,full):
            if i<len(family) and family[i] not in ordered: ordered.append(family[i])
    if alternate_model and last in ordered and len(ordered)>1:
        ordered=[m for m in ordered if m!=last]+[last]
    cooldown=st.session_state.setdefault('hse_model_cooldown_v441',{})
    failures=[]; tried=0
    eligible=[m for m in ordered if cooldown.get(m,0)<=time.monotonic()]
    # Try schema, another model, then a plain-text JSON response if structured mode fails.
    plan=[(m,'schema') for m in eligible[:2]]+[(m,'plain') for m in eligible[:2]]+[(m,'schema') for m in eligible[2:]]
    for model,mode in plan:
        remaining=deadline-time.monotonic()
        if remaining<12 or tried>=6: break
        if cooldown.get(model,0)>time.monotonic(): continue
        tried+=1
        config={'candidateCount':1,'maxOutputTokens':8192,'temperature':0.2}
        if mode=='schema':
            config.update({'responseMimeType':'application/json','responseSchema':HSE_SCREEN_SCHEMA})
            if re.match(r'gemini-3(?:\.|-)',model):
                config['thinkingConfig']={'thinkingLevel':'MINIMAL' if 'lite' in model else 'LOW'}
        # Plain mode omits schema, MIME override and thinking config for compatibility.
        parts=[{'text':prompt},{'inlineData':{'mimeType':'image/jpeg','data':image.split(',',1)[1]}}]
        label=f'{model} ({mode})'
        try:
            r=requests.post('https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent',
                headers={'x-goog-api-key':key},json={'contents':[{'role':'user','parts':parts}],'generationConfig':config},
                timeout=(6,min(38,max(5,remaining-7))))
            if r.status_code in (401,403):
                raise GeminiUnavailable('Gemini authorization failed. Check API key and permissions.')
            if not r.ok:
                failures.append(f'{label}: HTTP {r.status_code}')
                if r.status_code==404: cooldown[model]=time.monotonic()+3600
                elif r.status_code==429:
                    try: delay=float(r.headers.get('Retry-After',60))
                    except (ValueError,TypeError): delay=60
                    cooldown[model]=time.monotonic()+max(60,min(900,delay))
                elif r.status_code in (500,502,503,504): cooldown[model]=time.monotonic()+20
                # HTTP 400 in schema mode may mean unsupported settings; try plain mode later.
                continue
            try: screen=parse_hse_response(r.json())
            except HSEPhotoBlocked: raise
            except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
                # Our parser messages, not raw response bodies or output, are safe diagnostics.
                detail=str(exc) if type(exc) is ValueError and len(str(exc))<100 else 'Invalid response structure'
                failures.append(f'{label}: {detail}')
                continue
            st.session_state['hse_last_model']=model
            st.session_state['hse_last_diagnostics_v441']=failures+[f'{label}: success']
            return screen
        except requests.RequestException:
            failures.append(label+': connection/timeout')
            cooldown[model]=time.monotonic()+10
    st.session_state['hse_last_diagnostics_v441']=failures
    raise GeminiUnavailable('HSE photo analysis paused. Previously saved photos and remaining queue are safe. '+('; '.join(failures) or 'All eligible models are cooling down or the run time limit was reached.'))

def hse_analysis_image(data,photo_fraction):
    # Analyze only photo pixels, then map y-coordinates to the credited game image.
    from PIL import Image
    if not 0<photo_fraction<=1: raise ValueError('Invalid photograph fraction')
    if photo_fraction>=1: return data
    im=Image.open(BytesIO(base64.b64decode(data.split(',',1)[1],validate=True)))
    photo=im.crop((0,0,im.width,round(im.height*photo_fraction)))
    b=BytesIO();photo.save(b,format='JPEG',quality=90)
    return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def hse_rejection_reasons(obj):
    reasons=[]
    if not obj['real_photo']: reasons.append('Not confirmed as a real photograph')
    if not obj['relevant_scene']: reasons.append('Not relevant to petroleum-retail or associated maintenance safety')
    if not obj['privacy_ok']: reasons.append('Privacy or graphic-content concern')
    if obj['branding']=='competitor': reasons.append('Competitor oil-company branding detected')
    elif obj['branding']=='uncertain': reasons.append('Oil-company branding could not be confirmed')
    return reasons

def hse_screen(data,photo_fraction=1.0,deadline=None,min_hazards=2,alternate_model=False):
    analysis_data=hse_analysis_image(data,photo_fraction)
    prompt=(
      'Inspect this real photograph for Pakistani petroleum retail workplace safety training. '
      'Relevant settings include petrol station, electrical/DB room, generator, tanker access, workshop, car wash, maintenance or related industrial safety. '
      'Reject unrelated scenes, artwork, uncertain AI-looking photographs, graphic injury, close identifiable faces, personal information or readable vehicle plates. '
      'Inspect all visible oil company logos, text, signage, clothing and trade dress. Only unbranded or Pakistan State Oil (PSO) acceptable; use competitor or uncertain otherwise. '
      'Return exactly one complete JSON object with Boolean real_photo, relevant_scene, privacy_ok; branding exactly unbranded, PSO, competitor or uncertain; hazards array. '
      'Each hazard is an object with xmin, ymin, xmax, ymax (INTEGER 0 to 1000, relative to full photo from top-left), '
      'description, category, action. Example of coordinate format only: xmin 120, ymin 220, xmax 350, ymax 410. '
      'Category is one of Mechanical, Electrical, Fire and explosion, Trip / fall, Housekeeping, Emergency access, Environmental, Other. '
      'Inspect the full photo systematically: floor and paths, equipment, cables and panels, storage, fire access, height/edge protection, and visible work activity. '
      'Look at the entire scene, including background and smaller visible details, not just its central subject. '
      'Only clearly visible hazards, no assumptions about hidden wiring, live electricity, chemical contents, fuel leaks or missing permits. '
      'Do not invent hazards or duplicate observations. Use tight boxes. For each action, use concise safe corrective actions under authorized procedures; '
      'escalate to competent personnel, never instruct untrained people to touch exposed wiring or hazardous equipment. '
      'Maximum 10 hazards; if unsafe or no clear hazards return an empty hazards array. No prose outside JSON.'
    )
    if alternate_model: prompt+=' Make an independent visual inspection. If something is not clearly supported by the photograph, omit it.'
    try: obj=hse_gemini_screen(prompt,analysis_data,deadline,alternate_model=alternate_model)
    except HSEPhotoBlocked as exc: return None,str(exc)
    rejected=hse_rejection_reasons(obj)
    if rejected: return None,'; '.join(rejected)
    obj['analysis_model']=st.session_state.get('hse_last_model','unknown')
    hazards=obj['hazards']
    if len(hazards)<min_hazards: return None,f'Only {len(hazards)} clear hazards; at least {min_hazards} required for this import'
    for h in hazards:
        h[1]*=photo_fraction
        h[3]*=photo_fraction
    validate_ai_draft(hazards,True)
    return obj,None

def hse_screen_discovery(data,fraction,deadline,keep_single,second_look):
    # Never tell the second model how many hazards it should find, never union
    # unverified observations, and do not double-call irrelevant/unsafe photographs.
    screen,reason=hse_screen(data,fraction,deadline,min_hazards=1)
    if not screen: return None,reason
    if len(screen['hazards'])>=2: return screen,None
    if second_look and deadline-time.monotonic()>35:
        try:
            alternative,why=hse_screen(data,fraction,deadline,min_hazards=1,alternate_model=True)
            if alternative and len(alternative['hazards'])>=2:
                alternative['second_look']='Independent second analysis produced 2+ observations; human review required'
                return alternative,None
            if not alternative and not str(why).startswith('Only 0 clear hazards'):
                return None,'Independent second look: '+str(why)
            screen['second_look']='Independent second analysis did not supply a complete multi-hazard map'
        except GeminiUnavailable:
            screen['second_look']='Second analysis temporarily unavailable; first map retained for review'
    if keep_single: return screen,None
    return None,'Only 1 clear hazard; at least 2 required for automatic qualification'

def hse_save_screened(data,screen,source_url,source_asset,rights):
    # Metadata and AI judgement travel with the draft for batch human review.
    metadata={**rights,'screening':'AI suggested; human verification pending','branding':screen['branding'],
              'model':screen.get('analysis_model',st.session_state.get('hse_last_model','unknown'))}
    return competition_rpc('ccd_admin_hse_save_v440',{'p_image':data,'p_hazards':screen['hazards'],
        'p_difficulty':1 if len(screen['hazards'])<=2 else 2 if len(screen['hazards'])<=5 else 3,
        'p_source_url':source_url,'p_source_asset':source_asset,'p_rights':json.dumps(metadata,ensure_ascii=False)})

def hse_scene_identity(row):
    return row.get('source_asset') or row.get('photo_key') or row['id']

def hse_approval_blocked(row):
    # Internet discoveries with fewer than two verified map entries are held for
    # review, never selected for batch or individual approval in this dashboard.
    return bool(row.get('source_asset')) and len(row.get('hazard_map') or [])<2

def hse_bank_progress(rows):
    ready={hse_scene_identity(r) for r in rows if len(r.get('hazard_map') or [])>=2}
    approved={hse_scene_identity(r) for r in rows if r['approved']}
    held={hse_scene_identity(r) for r in rows if not r['approved'] and hse_approval_blocked(r)}-ready
    return len(ready),len(approved),len(held)

def hse_discover_batch(state,rows,pack,custom):
    known={r.get('source_asset') for r in rows if r.get('source_asset')}
    source_counts={'Commons search':0,'Commons category':0,'Openverse':0}
    reports=[]; errors=[]; new=0
    def enqueue(items,provider,query):
        count=0
        for c in items:
            if c['asset'] not in known and c['asset'] not in state['queue'] and c['asset'] not in state['outcomes']:
                c['discovery']=provider;c['query']=query
                state['queue'][c['asset']]=c;count+=1
        source_counts[provider]+=count
        return count
    tokens=state.setdefault('hazard_tokens_v442',{})
    exhausted=state.setdefault('hazard_exhausted_v442',set())
    ov_pages=state.setdefault('openverse_pages_v442',{})
    for kind,q in hse_next_searches(state,pack,custom):
        tag=(kind,q)
        found=0; provider='Commons category' if kind=='category' else 'Commons search'
        if tag not in exhausted:
            try:
                fn=commons_category_candidates if kind=='category' else commons_candidates
                items,token=fn(q,tokens.get(tag))
                tokens[tag]=token
                if not token: exhausted.add(tag)
                found=enqueue(items,provider,q);new+=found
                reports.append(f'{provider} / {q}: {found} new candidates')
            except Exception as exc: errors.append(f'{provider} / {q}: {exc}')
        # Openverse remains a second discovery index for verified Commons files.
        if found<4 and kind=='text' and q not in state.setdefault('ov_exhausted_v442',set()):
            try:
                items,next_page=openverse_candidates(q,ov_pages.get(q,1))
                ov_pages[q]=next_page
                if next_page==1: state['ov_exhausted_v442'].add(q)
                count=enqueue(items,'Openverse',q);new+=count
                reports.append(f'Openverse / {q}: {count} new candidates')
            except Exception as exc: errors.append(f'Openverse / {q}: {exc}')
    return {'new':new,'counts':source_counts,'reports':reports,'errors':errors}

def hse_discovery(bank):
    with st.expander('Option C — Real HSE photo discovery & AI screening',expanded=False):
        rows=bank['hse']; ready,approved,held=hse_bank_progress(rows)
        st.metric('Distinct photos with 2+ mapped hazards',f'{ready} / 50')
        st.caption(f'{approved} distinct approved photos (including legacy scenes) • {held} one-hazard internet drafts needing review')
        st.caption('Hazard-focused searches and Commons safety categories prioritize real unsafe conditions. Openverse supplies additional Commons results. All photos require rights, branding, privacy and hazard review; nothing is approved automatically.')
        beyond=False
        if ready>=50:
            st.success('50-photo target reached. Review the drafts before allocating them.')
            beyond=st.checkbox('Allow additional photographs beyond the target',key='hse_beyond_target')
        pack=st.selectbox('Hazard search focus',list(HSE_SEARCH_PACKS),key='hse_pack_v442')
        custom=st.text_input('Optional specific search',placeholder='e.g. blocked fire exit workshop',key='hse_commons_query').strip()[:120]
        keep_single=st.checkbox('Keep one-hazard photos as review drafts',value=True,key='hse_keep_single_v442')
        st.caption('One-hazard internet drafts are not counted toward the 50-photo target or selectable for approval here until a genuine second hazard is mapped.')
        second_look=st.checkbox('Independent second look for one-hazard photos',value=True,key='hse_second_look_v442')
        st.caption('May use an additional Gemini analysis with fallback. It never requests a minimum number of hazards.')
        state=st.session_state.setdefault('hse_v440_search',{'cursor':0,'tokens':{},'queue':{},'outcomes':{}})
        details=state.setdefault('outcome_details_v442',{})
        if st.button('Discover more licensed photos',type='secondary',key='hse_discover'):
            report=hse_discover_batch(state,rows,pack,custom)
            state['last_discovery_v442']=report
        report=state.get('last_discovery_v442')
        if report:
            st.write(f"{report['new']} new licensed candidates queued ("+', '.join(f'{k}: {v}' for k,v in report['counts'].items())+').')
            if report['errors']: st.warning('; '.join(report['errors']))
            if st.checkbox('Show search details',key='hse_search_details_v442'):
                for line in report['reports']: st.caption(line)
        known={r.get('source_asset') for r in rows if r.get('source_asset')}
        for asset in known: state['queue'].pop(asset,None)
        queued=hse_order_candidates(state['queue'])
        st.write(f'{len(queued)} candidates waiting • {len(state["outcomes"])} processed this session')
        if st.checkbox('Show queued candidate sources',key='hse_candidate_sources'):
            for c in queued[:20]:
                st.write(c['title']);st.caption(f"{c['license']} | {c.get('discovery','Commons')} | {c['source_url']}")
            if len(queued)>20: st.caption(f'First 20 of {len(queued)} queued candidates')
        if queued and st.button('Skip next candidate',key='hse_skip_candidate'):
            asset=queued[0]['asset'];state['outcomes'][asset]='Skipped by administrator'
            details[asset]=queued[0]['title'];state['queue'].pop(asset,None);st.rerun()
        max_attempts=st.selectbox('Maximum photos to analyze in this run',[3,5,10,15,20],index=3,key='hse_run_count')
        has_key=bool(str(st.secrets.get('GEMINI_API_KEY','')).strip())
        if not has_key: st.warning('Set GEMINI_API_KEY in Streamlit Secrets before AI photo analysis. Discovery does not require a key.')
        if st.button('Analyze / save next photo batch',type='primary',disabled=not queued or (ready>=50 and not beyond) or not has_key,key='hse_analyze'):
            added=0;single=0;attempted=0;status=st.empty();deadline=time.monotonic()+230;paused=None
            bar=st.progress(0)
            for c in queued[:max_attempts]:
                if (ready+added>=50 and not beyond) or deadline-time.monotonic()<25: break
                attempted+=1;status.write(f'Analyzing {c["title"]} • {added} qualified, {single} review drafts saved')
                asset=c['asset'];details[asset]=c['title']
                try:
                    raw=download_commons(c)
                    data,fraction=hse_prepare_image(raw,c)
                    screen,reason=hse_screen_discovery(data,fraction,deadline,keep_single,second_look)
                    if not screen: state['outcomes'][asset]=reason
                    else:
                        n=len(screen['hazards'])
                        rights={k:c[k] for k in ('title','author','attribution','license','license_url','source_url')}
                        rights.update({'photo_fraction':fraction,'discovery':c.get('discovery','Commons'),'search_query':c.get('query',''),
                            'review_status':'Additional genuine hazard must be mapped' if n<2 else 'Ready for administrator review',
                            'second_look':screen.get('second_look','Not used')})
                        result=hse_save_screened(data,screen,c['source_url'],asset,rights)
                        if result['inserted']:
                            if n>=2: added+=1;state['outcomes'][asset]=f'Saved qualified draft — {n} hazards'
                            else: single+=1;state['outcomes'][asset]='Saved review draft — 1 hazard; approval held'
                        else: state['outcomes'][asset]='Already present'
                    state['queue'].pop(asset,None)
                except ValueError as exc:
                    if isinstance(exc,GeminiUnavailable) or 'gemini' in str(exc).lower():
                        paused=str(exc);break
                    state['outcomes'][asset]='Rejected: '+str(exc);state['queue'].pop(asset,None)
                except Exception as exc:
                    paused='Processing paused: '+str(exc);break
                bar.progress(min(1,attempted/max_attempts))
            st.session_state['hse_v442_message']={'saved':added,'single':single,'attempted':attempted,'paused':paused}
            st.rerun()
        message=st.session_state.get('hse_v442_message')
        if message:
            st.write(f"{message['saved']} new 2+ hazard drafts saved • {message['single']} one-hazard review drafts • {message['attempted']} candidates attempted.")
            if message['paused']: st.warning(message['paused']+' • Remaining queue is retained; retry after resolving the issue.')
        if state['outcomes'] and st.checkbox('Show screening outcomes',key='hse_show_outcomes'):
            from collections import Counter
            outcomes=list(state['outcomes'].items())
            counts=Counter(v for k,v in outcomes)
            for reason,count in counts.most_common(): st.write(f'**{count}** — {reason}')
            st.caption('Most recent photos (full messages, no horizontal scrolling):')
            for key,outcome in reversed(outcomes[-30:]):
                with st.container(border=True):
                    st.write(details.get(key,key));st.write(outcome)
                    if re.fullmatch(r'commons:[0-9]+',key): st.write('https://commons.wikimedia.org/?curid='+key.split(':',1)[1])
        if st.checkbox('Show AI photo-analysis diagnostics',key='hse_ai_diagnostics_v441'):
            diagnostics=st.session_state.get('hse_last_diagnostics_v441',[])
            st.write('Last photo analysis: '+(' | '.join(diagnostics) if diagnostics else 'No completed AI request yet.'))
            if st.button('Refresh available Gemini models',key='hse_gemini_refresh_v441'):
                try:
                    models=gemini_models(force=True)
                    st.write('Discovered Flash models: '+', '.join(m for m in models if 'flash' in m and not m.startswith('gemini-2.5')))
                except Exception as exc: st.warning(str(exc))
        st.caption('When suitable publicly licensed photographs are scarce, use authorized PSO outlet photos. Never invent extra hazards to meet the target.')

def hse_bulk_upload(bank):
    with st.expander('Bulk upload authorized real HSE photographs'):
        files=st.file_uploader('Select authorized real photographs',type=['jpg','jpeg','png','webp'],accept_multiple_files=True,key='bulk_hse')
        rights=st.checkbox('I have permission to reuse and send these photographs to AI',key='hse_bulk_rights')
        has_key=bool(str(st.secrets.get('GEMINI_API_KEY','')).strip())
        if not has_key: st.caption('AI analysis requires GEMINI_API_KEY. A manual single-photo draft remains available below.')
        if st.button('Analyze and save uploaded photographs',disabled=not rights or not files or not has_key,key='hse_bulk_process'):
            deadline=time.monotonic()+230;done=0;added=0
            for f in files:
                if deadline-time.monotonic()<25: break
                try:
                    if f.size>10*1024*1024: raise ValueError('Maximum file size 10 MB')
                    data,fraction=hse_prepare_image(f.getvalue())
                    screen,reason=hse_screen(data,fraction,deadline,min_hazards=1)
                    if not screen: st.warning(f.name+': '+reason);continue
                    result=hse_save_screened(data,screen,None,None,{'title':f.name,'license':'Administrator-authorized real photo','source':'Authorized upload'})
                    added+=int(result['inserted']);done+=1;st.write(f.name+(': draft saved' if result['inserted'] else ': already present'))
                except GeminiUnavailable as exc: st.warning(str(exc));break
                except Exception as exc: st.warning(f.name+': '+str(exc))
            st.info(f'{added} new draft photos saved; {done} saved/already present. Click Refresh question counts to refresh. Re-upload/retry safely if processing paused.')

def hse_overlay(raw,hazards):
    from PIL import Image, ImageDraw
    im=Image.open(BytesIO(base64.b64decode(raw.split(',',1)[1],validate=True))).convert('RGB')
    d=ImageDraw.Draw(im)
    for n,h in enumerate(hazards,1):
        x,y,X,Y=h[:4]; d.rectangle((x*im.width,y*im.height,X*im.width,Y*im.height),outline='#ff4036',width=max(3,im.width//220))
        d.text((x*im.width+3,y*im.height+3),str(n),fill='yellow',stroke_width=2,stroke_fill='black')
    return im

def hse_metadata(row):
    try:
        info=json.loads(row.get('source') or '')
        return info if isinstance(info,dict) else {}
    except (TypeError,ValueError): return {}

def hse_review_batches(bank):
    drafts=[r for r in bank['hse'] if not r['approved']]
    approved={hse_scene_identity(r) for r in bank['hse'] if r['approved']}
    with st.expander('Review & approve HSE drafts in batches',expanded=False):
        notice=st.session_state.pop('hse_v440_approval',None)
        if notice: st.success(notice)
        if not drafts:
            st.info('No HSE drafts awaiting review.');return
        st.caption('Check visible rectangles, categories, corrective actions, photo rights and absence of competitor branding. Choose one revision per photo. Internet drafts with only one hazard must be edited before approval; active versions remain until a new revision is approved.')
        display=st.checkbox('Show review contact sheet',key='hse_sheet_show')
        if not display: return
        page=st.selectbox('Review page',list(range((len(drafts)+5)//6)),format_func=lambda p:f'{p+1} / {(len(drafts)+5)//6}',key='hse_sheet_page')
        selected=[]
        include_all=st.checkbox('Include all visible photos on this review page',key='hse_select_all_'+str(page))
        for row in drafts[page*6:page*6+6]:
            meta=hse_metadata(row); key=row['id']
            with st.container(border=True):
                st.write(meta.get('title') or f'Photo {key[:8]}')
                st.caption(f'{len(row["hazard_map"])} hazards | {meta.get("branding","Not screened / legacy")} | '+('Revision of approved photo' if hse_scene_identity(row) in approved else 'New photo'))
                if row.get('source_url'): st.write(row['source_url'])
                st.caption(meta.get('license') or str(row.get('source') or 'Check original rights'))
                if meta.get('author'): st.caption('Author: '+meta['author'])
                raw=competition_rpc('ccd_admin_bank_image',{'p_id':key})
                if raw and raw.startswith('data:image/jpeg;base64,'):
                    st.image(hse_overlay(raw,row['hazard_map']),use_container_width=True)
                    for n,h in enumerate(row['hazard_map'],1): st.write(f'{n}. **{h[5]}** — {h[4]} → {h[6]}')
                    if hse_approval_blocked(row):
                        st.warning('Review only: map a genuine second hazard in Review existing content before approval.')
                    elif include_all:
                        if not st.checkbox('Exclude this photo',key='hse_exclude_'+key,value=False): selected.append(key)
                    elif st.checkbox('Include in this approval batch',key='hse_select_'+key,value=False): selected.append(key)
                else: st.warning('Image unavailable — cannot approve.')
        confirm=st.checkbox('I verified selected photographs, rights, branding, hazard maps and corrective actions for TEST allocation',key='hse_bulk_confirm_'+str(page))
        if st.button(f'Approve selected TEST scenes ({len(selected)})',type='primary',disabled=not confirm or not selected,key='hse_bulk_approve'):
            try:
                count=competition_rpc('ccd_admin_hse_approve_v440',{'p_ids':selected})
                st.session_state['hse_v440_approval']=f'{count} reviewed scenes approved. Previous versions and historical scores preserved.'
                st.rerun()
            except Exception as exc: st.error(str(exc))

def normalized_click(value,display_size):
    # Component coordinates are CSS pixels. Prefer the returned rendered size.
    if not isinstance(value,dict) or 'x' not in value or 'y' not in value: return None
    try:
        w=float(value.get('width') or display_size[0]); h=float(value.get('height') or display_size[1])
        if w<=0 or h<=0: return None
        x=float(value['x'])/w;y=float(value['y'])/h
        if 0<=x<=1 and 0<=y<=1: return round(x,5),round(y,5)
    except (TypeError,ValueError,ZeroDivisionError): pass
    return None

def revise_scene(row,raw):
    if not raw or not raw.startswith('data:image/jpeg;base64,'): return
    st.subheader('Edit hazard locations and corrective actions')
    st.caption('Tap a location, let AI identify a visible missed hazard, or add/edit/remove a marker manually. Save creates a new TEST draft revision; the current approved version and historical scores remain intact.')
    rid=row['id']; statekey='hse_edit_v440_'+rid
    state=st.session_state.setdefault(statekey,{'hazards':json.loads(json.dumps(row['hazard_map'])),'point':[.5,.5],'version':0,'last_click':None})
    hazards=state['hazards']; version=state['version']; key=rid+'_'+str(version)
    overlay=hse_overlay(raw,hazards)
    # A fixed mobile-sized preview avoids coordinate drift. The source resolution stays unchanged.
    display=overlay.copy(); display.thumbnail((280,700))
    point=state['point']
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates
        value=streamlit_image_coordinates(display,width=display.width,key='hse_click_'+key,cursor='crosshair')
        found=normalized_click(value,display.size)
        if found and value!=state['last_click']:
            state['last_click']=dict(value);state['point']=list(found);point=state['point']
    except (ImportError,TypeError,ValueError):
        st.image(display)
        st.caption('Tap component unavailable; use the precise location sliders below.')
    st.write(f'Selected point: {point[0]*100:.1f}% from left, {point[1]*100:.1f}% from top')
    with st.expander('Set point manually / fine tune'):
        x=st.number_input('Horizontal %',0.,100.,float(point[0]*100),step=0.5,key='hse_point_x_'+key)
        y=st.number_input('Vertical %',0.,100.,float(point[1]*100),step=0.5,key='hse_point_y_'+key)
        if st.button('Use this point',key='hse_set_'+key):
            state['point']=[x/100,y/100];state['version']+=1;st.rerun()
    point=state['point']
    if st.button('AI identify hazard at selected point',type='primary',disabled=len(hazards)>=10,key='hse_ai_'+key):
        try:
            fraction=hse_metadata(row).get('photo_fraction',1.0)
            if type(fraction) not in (int,float) or not 0<fraction<=1: fraction=1.0
            if point[1]>=fraction: raise ValueError('Select a point inside the photograph, not the credit footer')
            photo=hse_analysis_image(raw,fraction)
            px,py=round(point[0]*1000),round(point[1]/fraction*1000)
            prompt=(f'Inspect this workplace photo at point x={px}, y={py} on the 0–1000 grid. '
                'Return exactly one JSON object with booleans real_photo, relevant_scene, privacy_ok, '
                'branding (unbranded, PSO, competitor or uncertain), and hazards array. '
                'Only suggest ONE clearly visible distinct hazard containing that point, or hazards=[] if none. '
                'Each hazard object includes integer xmin,ymin,xmax,ymax between 0 and 1000, description, category, action. '
                'Allowed categories: '+', '.join(HSE_CATEGORIES)+'. Use safe authorized corrective actions. '
                'Ignore credit text. Never infer hidden hazards or create an observation simply because a point was tapped.')
            result=hse_gemini_screen(prompt,photo)
            rejected=hse_rejection_reasons(result)
            if rejected: raise ValueError('; '.join(rejected))
            h=result['hazards']
            for item in h: item[1]*=fraction;item[3]*=fraction
            validate_ai_draft(h,True)
            if len(h)!=1 or not (h[0][0]<=point[0]<=h[0][2] and h[0][1]<=point[1]<=h[0][3]): raise ValueError('No clearly visible hazard at the selected point')
            if any(max(abs(h[0][i]-old[i]) for i in range(4))<.025 and h[0][5]==old[5] for old in hazards): raise ValueError('This hazard is already mapped')
            hazards.append(h[0]);state['version']+=1;st.rerun()
        except Exception as exc: st.warning(str(exc))
    if st.button('Add marker manually at selected point',disabled=len(hazards)>=10,key='hse_add_'+key):
        x,y=state['point'];hazards.append([max(0,x-.035),max(0,y-.035),min(1,x+.035),min(1,y+.035),'Describe visible hazard','Other','Specify safe corrective action'])
        state['version']+=1;st.rerun()
    if hazards:
        st.write(f'{len(hazards)} mapped hazards')
        idx=st.selectbox('Choose marker to edit or delete',list(range(len(hazards))),
                         format_func=lambda i:f'{i+1}. {hazards[i][5]} — {hazards[i][4]}',key='hse_pick_'+key)
        item=hazards[idx]
        with st.form('hse_edit_form_'+key+'_'+str(idx)):
            description=st.text_area('Visible hazard',item[4])
            category=st.selectbox('Hazard category',HSE_CATEGORIES,index=HSE_CATEGORIES.index(item[5]))
            action=st.text_area('Corrective action',item[6])
            c1,c2=st.columns(2)
            with c1:
                x1=st.number_input('Left %',0.,100.,float(item[0]*100),step=.5)
                y1=st.number_input('Top %',0.,100.,float(item[1]*100),step=.5)
            with c2:
                x2=st.number_input('Right %',0.,100.,float(item[2]*100),step=.5)
                y2=st.number_input('Bottom %',0.,100.,float(item[3]*100),step=.5)
            if st.form_submit_button('Apply marker changes'):
                proposal=[x1/100,y1/100,x2/100,y2/100,description.strip(),category,action.strip()]
                try: validate_ai_draft([proposal],True)
                except ValueError as exc: st.error(str(exc))
                else:
                    hazards[idx]=proposal;state['version']+=1;st.rerun()
        if st.button('Remove selected marker',key='hse_delete_'+key):
            hazards.pop(idx);state['version']+=1;st.rerun()
    else: st.info('No markers. Add at least one real observation before saving.')
    if st.button('Discard unsaved edits',key='hse_reset_'+key):
        st.session_state.pop(statekey,None);st.rerun()
    if st.button('Save new scene revision as TEST draft',disabled=not hazards or hazards==row['hazard_map'],key='hse_save_revision_'+key):
        try:
            validate_ai_draft(hazards,True)
            if any(h[4]=='Describe visible hazard' or h[6]=='Specify safe corrective action' for h in hazards):
                raise ValueError('Complete the description and corrective action of every marker')
            result=competition_rpc('ccd_admin_scene_revision',{'p_id':rid,'p_content':hazards})
            st.session_state.pop(statekey,None)
            st.session_state['hse_v440_editor_notice']=f'New revision saved as draft ({str(result)[:8]}). Review and approve the new revision when ready.'
            st.rerun()
        except Exception as exc: st.error(str(exc))

def hse_manual_draft():
    # Keeps the former manual single-image path available when Gemini is unavailable.
    from PIL import Image
    uploaded=st.file_uploader('Upload a real, authorized HSE photo',type=['jpg','jpeg','png','webp'],key='hse_single_file')
    rights=st.checkbox('I have rights to use this real PSO or unbranded photo; no competitor signage or private details',key='hse_single_rights')
    if not uploaded or not rights: return
    if uploaded.size>10*1024*1024: st.warning('Maximum size 10 MB');return
    data,fraction=hse_prepare_image(uploaded.getvalue())
    raw=base64.b64decode(data.split(',',1)[1]); im=Image.open(BytesIO(raw))
    fp=__import__('hashlib').sha256(raw).hexdigest()
    st.image(im,caption='Exact image used by employees for mapping')
    if st.button('AI screen and suggest hazard map',key='hse_single_ai'):
        try:
            screen,reason=hse_screen(data,fraction,min_hazards=1)
            if not screen:
                st.session_state['hse_manual_rejected_'+fp]=reason;st.warning(reason)
            else:
                st.session_state.pop('hse_manual_rejected_'+fp,None)
                st.session_state['hse_manual_map_'+fp]=json.dumps(screen['hazards'],indent=2)
        except Exception as exc: st.warning(str(exc))
    default=st.session_state.get('hse_manual_map_'+fp,'[]')
    draft=st.text_area('Hazard map JSON (optional manual mapping)',value=default,height=220,key='hse_single_map_'+fp+'_'+str(hash(default)))
    difficulty=st.selectbox('Difficulty',[1,2,3],index=1,key='hse_single_difficulty')
    if st.button('Preview hazard rectangles',key='hse_single_preview'):
        try:
            h=validate_ai_draft(json.loads(draft),True);st.image(hse_overlay(data,h))
        except Exception as exc: st.warning(str(exc))
    rejected=st.session_state.get('hse_manual_rejected_'+fp)
    if rejected: st.warning('AI screening rejected this photo: '+rejected+'. Select another image.')
    if st.button('Save authorized HSE draft',key='hse_single_save',disabled=bool(rejected)):
        try:
            h=validate_ai_draft(json.loads(draft),True)
            if not h: raise ValueError('At least one visible hazard is required')
            rights_data=json.dumps({'title':uploaded.name,'license':'Administrator-authorized real photo','source':'Authorized manual upload','screening':'Administrator attestation; review required','branding':'Administrator attestation'})
            result=competition_rpc('ccd_admin_hse_save_v440',{'p_image':data,'p_hazards':h,'p_difficulty':difficulty,'p_source_url':None,'p_source_asset':None,'p_rights':rights_data})
            st.session_state['hse_v440_editor_notice']='New HSE draft saved' if result['inserted'] else 'This image is already in the bank'
            st.rerun()
        except Exception as exc: st.error(str(exc))

def bank_page():
    st.header('Question & Hazard Bank — TEST ONLY')
    if st.session_state.get('gemini_last_model'): st.caption('Last successful AI model: '+st.session_state['gemini_last_model'])
    st.caption('New content is saved unapproved. Review before allocation. Existing game uses six questions and two scenes; this update does not change that count.')
    bank=competition_rpc('ccd_admin_bank_list',{})
    a,b=st.columns(2)
    a.metric('Approved customer service questions',f"{sum(x['approved'] for x in bank['cs'])} / 200")
    b.metric('Approved HSE scenes',f"{len({hse_scene_identity(x) for x in bank['hse'] if x['approved']})} / 50")
    editor_notice=st.session_state.pop('hse_v440_editor_notice',None)
    if editor_notice: st.success(editor_notice)
    bulk_tools(bank)
    mode=st.radio('Content type',['Customer Service','HSE Hazard'],horizontal=True)
    game='cs' if mode=='Customer Service' else 'hse'
    with st.expander('Create draft',expanded=True):
        if game=='cs':
            topic=st.text_input('Scenario topic','Customer complaint at a petrol station')
            if st.button('Generate AI question'):
                st.session_state['cs_draft']=json.dumps(gemini_draft('Create one realistic petrol station customer service scenario on '+topic+'. Return JSON object with title, prompt, options (six distinct strings ordered best to worst), marks exactly [100,80,60,40,20,0]. Avoid unsupported company policy claims.'),ensure_ascii=False,indent=2)
            default={'title':'','prompt':'','options':['']*6,'marks':[100,80,60,40,20,0]}
            draft=st.text_area('Editable question JSON',value=st.session_state.get('cs_draft',json.dumps(default,indent=2)),height=300,key='cs_editor_'+str(hash(st.session_state.get('cs_draft',''))))
            if st.button('Save question draft'):
                competition_rpc('ccd_admin_bank_add',{'p_game':game,'p_content':json.loads(draft),'p_image':None,'p_difficulty':None,'p_source':None}); st.rerun()
        else:
            hse_manual_draft()
    st.subheader('Review existing content')
    rows=bank[game]
    if not rows: st.info('No items'); return
    byid={r['id']:r for r in rows}
    selected=st.selectbox('Select item',list(byid),format_func=lambda k: ('Approved' if byid[k]['approved'] else 'Unapproved')+' | '+(byid[k].get('content',{}).get('title') or hse_metadata(byid[k]).get('title') or 'HSE scene')+' | '+k[:8])
    row=byid[selected]
    if game=='cs': st.json(row['content'])
    else:
        meta=hse_metadata(row)
        if meta.get('title'): st.write(meta['title'])
        if row.get('source_url'): st.write(row['source_url'])
        if meta.get('license'): st.caption(meta['license'])
        raw=competition_rpc('ccd_admin_bank_image',{'p_id':selected})
        if raw and raw.startswith('data:image/'):
            from PIL import Image, ImageDraw
            preview=Image.open(BytesIO(base64.b64decode(raw.split(',',1)[1]))).convert('RGB'); draw=ImageDraw.Draw(preview)
            for n,h in enumerate(row['hazard_map'],1):
                x,y,X,Y=h[:4]; draw.rectangle((x*preview.width,y*preview.height,X*preview.width,Y*preview.height),outline='red',width=4); draw.text((x*preview.width,y*preview.height),str(n),fill='yellow',stroke_width=2,stroke_fill='black')
            st.image(preview)
        st.json(row['hazard_map'])
        revise_scene(row,raw)
    confirmed=st.checkbox('I reviewed the content, scoring and image rights',key='review_'+selected)
    action=st.selectbox('Action',['approve','disable','delete'])
    typed=st.text_input('Type DELETE for permanent deletion') if action=='delete' else ''
    approval_held=game=='hse' and action=='approve' and hse_approval_blocked(row)
    if approval_held: st.warning('This internet draft needs at least two genuine mapped hazards before approval.')
    if st.button('Apply content action',disabled=not confirmed or approval_held or (action=='delete' and typed!='DELETE')):
        if game=='hse' and action=='approve':
            competition_rpc('ccd_admin_hse_approve_v440',{'p_ids':[selected]})
        else: competition_rpc('ccd_admin_bank_status',{'p_game':game,'p_id':selected,'p_action':action})
        st.rerun()

workspace=st.sidebar.radio('Workspace',['Attendance','Champions League (TEST)','Question & Hazard Bank (TEST)'])
if workspace=='Question & Hazard Bank (TEST)':
    try: bank_page()
    except Exception as exc: st.error('Content operation failed: '+str(exc))
    st.stop()

if workspace == "Champions League (TEST)":
    st.header("CCD Champions League — TEST ONLY")
    st.warning("Official competition remains disabled. All scores shown here are test scores.")
    try:
        events = competition_rpc("ccd_admin_test_events", {})
        with st.form("new_test_event"):
            title = st.text_input("Test event title")
            start = st.text_input("Start (PKT)", placeholder="2026-12-15 09:00")
            end = st.text_input("End (PKT)", placeholder="2026-12-15 18:00")
            if st.form_submit_button("Create disabled test event"):
                tz = ZoneInfo("Asia/Karachi")
                s = datetime.strptime(start,"%Y-%m-%d %H:%M").replace(tzinfo=tz)
                e = datetime.strptime(end,"%Y-%m-%d %H:%M").replace(tzinfo=tz)
                competition_rpc("ccd_admin_test_event", {"p_title":title,"p_start":s.isoformat(),"p_end":e.isoformat()})
                st.rerun()
        tz = ZoneInfo("Asia/Karachi")
        def pkt(value):
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(tz)
        def status(ev):
            now = datetime.now(tz)
            if ev.get("archived_at"): return "Archived"
            if pkt(ev["ends_at"]) <= now: return "Expired"
            if not ev["allocation_test_enabled"]: return "Disabled"
            if pkt(ev["starts_at"]) > now: return "Scheduled"
            return "Active"
        show_archived = st.checkbox("Show archived events")
        visible = [ev for ev in events if show_archived or not ev.get("archived_at")]
        if visible:
            by_id = {ev['id']:ev for ev in visible}
            selected = st.selectbox("Test event", list(by_id), format_func=lambda k: f"{by_id[k]['title']} | {pkt(by_id[k]['starts_at']):%d %b %Y %H:%M} PKT | {status(by_id[k])} | {k[:8]}")
            event = by_id[selected]
            st.write("Status:", status(event), "| Allocation enabled:", event['allocation_test_enabled'])
            st.caption(f"{pkt(event['starts_at']):%d %b %Y %H:%M} – {pkt(event['ends_at']):%d %b %Y %H:%M} PKT")
            confirm = st.checkbox("Confirm allocation change", key="toggle_"+selected)
            if st.button("Disable test allocation" if event['allocation_test_enabled'] else "Enable test allocation", disabled=not confirm or bool(event.get('archived_at'))):
                competition_rpc("ccd_admin_test_toggle", {"p_event":selected,"p_enabled":not event['allocation_test_enabled']})
                st.rerun()
            def manage(action, title=None, start=None, end=None):
                competition_rpc("ccd_admin_test_manage", {"p_event":selected,"p_action":action,"p_title":title,"p_start":start,"p_end":end})
                st.rerun()
            with st.expander("Edit, archive or delete selected event"):
                if event['allocation_test_enabled']:
                    st.info("Disable allocation before making changes.")
                elif event.get('archived_at'):
                    if st.button("Restore archived event (disabled)"): manage("restore")
                else:
                    st.caption("Editing and permanent deletion are restricted to events without attempts. Archive events with participation history.")
                    with st.form("edit_"+selected):
                        title = st.text_input("Event title", value=event['title'])
                        start = st.text_input("Start (PKT)", value=pkt(event['starts_at']).strftime("%Y-%m-%d %H:%M"))
                        end = st.text_input("End (PKT)", value=pkt(event['ends_at']).strftime("%Y-%m-%d %H:%M"))
                        if st.form_submit_button("Save event changes"):
                            manage("edit",title,datetime.strptime(start,"%Y-%m-%d %H:%M").replace(tzinfo=tz).isoformat(),datetime.strptime(end,"%Y-%m-%d %H:%M").replace(tzinfo=tz).isoformat())
                    if st.button("Archive event (preserve history)"): manage("archive")
                    typed = st.text_input("Type DELETE to permanently remove this empty event", key="delete_"+selected)
                    if st.button("Permanently delete event", disabled=typed!="DELETE"): manage("delete")
            df = pd.DataFrame(competition_rpc("ccd_admin_test_report", {"p_event":event['id']}))
            if df.empty:
                st.info("No submitted test results")
            else:
                for tab, rank in zip(st.tabs(["Combined","HSE Hazard","Customer Service"]), ["combined_rank","hse_rank","cs_rank"]):
                    with tab:
                        view = df[df[rank].notna()].sort_values(rank).copy()
                        view['Medal'] = view[rank].map({1:'Gold',2:'Silver',3:'Bronze'}).fillna('')
                        st.dataframe(view, hide_index=True)
                buf = BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                    for sheet, rank in [("Combined","combined_rank"),("HSE","hse_rank"),("Customer Service","cs_rank")]:
                        safe = df[df[rank].notna()].sort_values(rank).copy()
                        for col in ['employee_name','employee_code']:
                            safe[col] = safe[col].map(lambda x: "'"+str(x) if str(x).startswith(('=','+','-','@','\t','\r')) else str(x))
                        safe.to_excel(writer,sheet_name=sheet,index=False)
                st.download_button("Download test results Excel",buf.getvalue(),"CCD_TEST_results.xlsx")
    except Exception as exc:
        st.error("Competition operation failed: "+str(exc))
    st.stop()


# V2.0 — authorized administrator master upload. The database remains the
# source of truth. No upload is committed until preview and confirmation.
st.subheader("📍 Outlet GPS Master")
st.caption("Upload an Excel (.xlsx) or CSV master with Code, Name, Latitude and Longitude. "
           "Existing outlet codes are updated; new codes are added. Missing codes are never deleted.")

@st.cache_data(ttl=120, show_spinner=False)
def load_outlet_master():
    headers = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
    result = []
    for offset in range(0, 100000, 1000):
        response = requests.get(f"{BASE}/rest/v1/outlets", headers=headers,
            params={"select":"code,name,latitude,longitude",
                    "order":"code.asc", "limit":1000, "offset":offset}, timeout=30)
        response.raise_for_status()
        page = response.json()
        result.extend(page)
        if len(page) < 1000:
            return pd.DataFrame(result)
    raise RuntimeError("Outlet Master exceeds 100,000 rows; upload disabled until pagination is extended.")

def normalize_outlet_master(upload):
    if upload.name.lower().endswith(".csv"):
        raw = pd.read_csv(upload, dtype=str, keep_default_na=False)
    else:
        raw = pd.read_excel(upload, dtype=str, engine="openpyxl", keep_default_na=False)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    aliases = {"outlet_code":"code", "outlet_name":"name", "lat":"latitude",
               "lattitude":"latitude", "lon":"longitude", "long":"longitude",
               "lng":"longitude", "langitude":"longitude"}
    raw = raw.rename(columns={c:aliases.get(c,c) for c in raw.columns})
    required_cols = ["code","name","latitude","longitude"]
    if any(list(raw.columns).count(c) != 1 for c in required_cols):
        raise ValueError("File must have exactly one column each for Code, Name, Latitude, Longitude.")
    master = raw[required_cols].copy()
    master["code"] = master["code"].astype(str).str.strip()
    master["name"] = master["name"].astype(str).str.strip()
    # Avoid accepting numeric codes accidentally converted to 114723.0
    master["code"] = master["code"].str.replace(r"\\.0$", "", regex=True)
    master["latitude"] = pd.to_numeric(master["latitude"], errors="coerce")
    master["longitude"] = pd.to_numeric(master["longitude"], errors="coerce")
    issues = []
    for idx, r in master.iterrows():
        errors = []
        if not r["code"] or not r["code"].isdigit():
            errors.append("Code must contain digits")
        if not r["name"] or len(r["name"]) > 200:
            errors.append("Name is blank or too long")
        if pd.isna(r["latitude"]) or not -90 <= r["latitude"] <= 90:
            errors.append("Invalid latitude")
        if pd.isna(r["longitude"]) or not -180 <= r["longitude"] <= 180:
            errors.append("Invalid longitude")
        if errors:
            issues.append({"Excel row": idx+2, "Code": r["code"], "Issue": "; ".join(errors)})
    duplicated = master["code"].duplicated(keep=False)
    for idx, r in master.loc[duplicated].iterrows():
        issues.append({"Excel row":idx+2, "Code":r["code"], "Issue":"Duplicate code in upload"})
    return master, pd.DataFrame(issues)

with st.expander("📤 Upload / update Outlet Master", expanded=False):
    try:
        current_master = load_outlet_master()
        st.caption(f"Current registered outlets: {len(current_master):,}")
        st.dataframe(current_master, use_container_width=True, hide_index=True)
        current_excel = BytesIO()
        with pd.ExcelWriter(current_excel, engine="openpyxl") as writer:
            current_master.to_excel(writer, sheet_name="Outlet Master", index=False)
        st.download_button("⬇️ Download current master", current_excel.getvalue(),
            file_name="CCD_Outlet_Master_Current.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        master_available = True
    except Exception as exc:
        st.error(f"Cannot retrieve Outlet Master: {exc}")
        master_available = False
        current_master = pd.DataFrame(columns=["code","name","latitude","longitude"])

    template = BytesIO()
    with pd.ExcelWriter(template, engine="openpyxl") as writer:
        pd.DataFrame([{"Code":"114723", "Name":"Test Outlet 114723",
                       "Latitude":24.8912, "Longitude":67.07735}]).to_excel(
                           writer, sheet_name="Outlet Master", index=False)
    st.download_button("⬇️ Download Excel master template", template.getvalue(),
        file_name="CCD_Outlet_Master_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    upload = st.file_uploader("Select master file", type=["xlsx","csv"], key="outlet_master_v20")
    if upload is not None and master_available:
        if upload.size > 5_000_000:
            st.error("File exceeds 5 MB. Split it into smaller uploads.")
        else:
            try:
                proposed, issues = normalize_outlet_master(upload)
                st.write(f"**Rows received:** {len(proposed):,}")
                if proposed.empty:
                    st.error("The uploaded file contains no outlet records.")
                elif not issues.empty:
                    st.error("Upload blocked. Correct the following errors and upload again.")
                    st.dataframe(issues, use_container_width=True, hide_index=True)
                else:
                    existing_codes = set(current_master["code"].astype(str))
                    proposed["Action"] = proposed["code"].map(
                        lambda c: "Update existing" if c in existing_codes else "Add new")
                    st.metric("New outlets", int((proposed["Action"]=="Add new").sum()))
                    st.metric("Existing outlets to update", int((proposed["Action"]=="Update existing").sum()))
                    st.dataframe(proposed, use_container_width=True, hide_index=True)
                    st.warning("Confirming will overwrite the name and GPS coordinates of matching outlet codes. "
                               "Existing attendance records are not deleted. Historical distance calculations "
                               "may change because the reporting view joins the current outlet master.")
                    confirm = st.checkbox("I have reviewed the master and approve these changes",
                                          key="confirm_outlet_master_v20")
                    if st.button("Apply outlet master to Supabase", type="primary",
                                 disabled=not confirm, key="apply_outlet_master_v20"):
                        payload = proposed[["code","name","latitude","longitude"]].to_dict("records")
                        headers = {"apikey":KEY, "Authorization":f"Bearer {KEY}",
                                   "Content-Type":"application/json",
                                   "Prefer":"resolution=merge-duplicates,return=minimal"}
                        # Small batches prevent oversized requests; report partial failures explicitly.
                        succeeded = 0
                        for begin in range(0,len(payload),100):
                            batch = payload[begin:begin+100]
                            response = requests.post(f"{BASE}/rest/v1/outlets",
                                headers=headers, params={"on_conflict":"code"},
                                json=batch, timeout=40)
                            if not response.ok:
                                st.error(f"Upload stopped after {succeeded} records. "
                                         f"Supabase HTTP {response.status_code}: {response.text[:300]}")
                                break
                            succeeded += len(batch)
                        if succeeded == len(payload):
                            st.success(f"Outlet Master synchronized successfully: {succeeded} records.")
                        if succeeded:
                            st.cache_data.clear()
            except Exception as exc:
                st.error(f"Could not process master file: {exc}")

@st.cache_data(ttl=120, show_spinner="Loading attendance visits...")
def load_visits():
    headers = {"apikey": KEY, "Authorization": f"Bearer {KEY}", "Accept": "application/json"}
    rows, size = [], 1000
    for offset in range(0, 100000, size):
        response = requests.get(f"{BASE}/rest/v1/attendance_visit_summary", headers=headers,
            params={"select":"*", "order":"in_time.desc.nullslast", "limit":size, "offset":offset}, timeout=40)
        if not response.ok:
            raise RuntimeError(f"Supabase HTTP {response.status_code}: {response.text[:300]}")
        chunk = response.json()
        rows.extend(chunk)
        if len(chunk) < size:
            return pd.DataFrame(rows), False
    return pd.DataFrame(rows), True

try:
    data, truncated = load_visits()
except Exception as exc:
    st.error(f"Could not load Supabase attendance summary: {exc}")
    st.stop()
if truncated:
    st.warning("First 100,000 visits loaded. Server-side pagination is needed for a larger dataset.")
if data.empty:
    st.info("No attendance visits have been recorded yet. The Outlet Master section above is still available.")
    st.stop()

# V2.8 device audit: retrieve event-level identifiers with admin-only service key.
# The visit summary view is unchanged; join by visit_id, not employee code.
@st.cache_data(ttl=120, show_spinner=False)
def load_device_audit():
    headers = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
    events = []
    for offset in range(0, 100000, 1000):
        response = requests.get(f"{BASE}/rest/v1/attendance_events", headers=headers,
            params={"select":"visit_id,event_type,employee_code,device_id,android_id_hash,device_manufacturer,device_model", "order":"received_at.asc",
                    "limit":1000, "offset":offset}, timeout=40)
        response.raise_for_status()
        chunk = response.json()
        events.extend(chunk)
        if len(chunk) < 1000:
            return pd.DataFrame(events), False
    return pd.DataFrame(events), True

try:
    audit_events, audit_truncated = load_device_audit()
except Exception as exc:
    st.error(f"Device audit unavailable. Apply V2.8 migration first: {exc}")
    st.stop()
if audit_truncated:
    st.warning("Device audit truncated at 100,000 events; device counts may be incomplete.")
if "visit_id" not in data.columns:
    st.error("The attendance visit summary must expose visit_id for device audit. No inferred joins will be made.")
    st.stop()
if audit_events.empty:
    audit_events = pd.DataFrame(columns=["visit_id", "event_type", "employee_code", "device_id", "android_id_hash", "device_manufacturer", "device_model"])
for col in ("visit_id", "event_type", "employee_code", "device_id", "android_id_hash", "device_manufacturer", "device_model"):
    if col not in audit_events.columns:
        audit_events[col] = ""
audit_events["device_id"] = audit_events["device_id"].fillna("").astype(str)
valid_events = audit_events.loc[audit_events["device_id"].str.startswith("CCD-")].copy()
# Across the fetched dataset, not only currently filtered visits.
device_employee_counts = valid_events.groupby("device_id")["employee_code"].nunique().to_dict()
visit_devices = valid_events.groupby("visit_id")["device_id"].agg(lambda ids: sorted(set(ids))).to_dict()
data["Device ID"] = data["visit_id"].map(lambda vid: ", ".join(visit_devices.get(vid, [])) or "Not recorded (older app)")
data["Distinct Employees on Device"] = data["visit_id"].map(
    lambda vid: max((device_employee_counts.get(dev, 0) for dev in visit_devices.get(vid, [])), default=0))
data["Device Audit Status"] = data["visit_id"].map(
    lambda vid: "IN/OUT device mismatch" if len(visit_devices.get(vid, [])) > 1
    else "Review — shared device" if any(device_employee_counts.get(dev, 0) > 1 for dev in visit_devices.get(vid, []))
    else "Normal" if visit_devices.get(vid, []) else "Not available")

# Additional device metadata (pseudonymous Android ID hash, manufacturer, model).
for field in ("android_id_hash", "device_manufacturer", "device_model"):
    audit_events[field] = audit_events[field].fillna("").astype(str)

def visit_metadata(field):
    return audit_events.groupby("visit_id")[field].agg(
        lambda vals: ", ".join(sorted({v for v in vals if v}))
    ).to_dict()

for source, target in (("android_id_hash", "Android ID Hash"),
                       ("device_manufacturer", "Device Manufacturer"),
                       ("device_model", "Device Model")):
    mapping = visit_metadata(source)
    data[target] = data["visit_id"].map(lambda vid: mapping.get(vid, "") or "Not recorded")
# Correlate reinstallations cautiously: Android ID may change on factory reset/signing-key changes.
valid_hash = audit_events.loc[audit_events["android_id_hash"].str.fullmatch(r"[0-9a-f]{64}")].copy()
hash_employee_counts = valid_hash.groupby("android_id_hash")["employee_code"].nunique().to_dict()
visit_hashes = valid_hash.groupby("visit_id")["android_id_hash"].agg(lambda vals: sorted(set(vals))).to_dict()
data["Distinct Employees on Android ID"] = data["visit_id"].map(
    lambda vid: max((hash_employee_counts.get(h, 0) for h in visit_hashes.get(vid, [])), default=0))
data["Device Audit Status"] = data.apply(
    lambda r: "Review — shared Android ID" if r["Distinct Employees on Android ID"] > 1
    and r["Device Audit Status"] in ("Normal", "Not available") else r["Device Audit Status"], axis=1)

# The V1.2 summary is the source of truth. Do not fabricate unavailable GPS coordinates.
for field in ("in_time", "out_time"):
    if field not in data.columns:
        data[field] = pd.NaT
    data[field] = pd.to_datetime(data[field], utc=True, errors="coerce")
    data[field + "_pkt"] = data[field].dt.tz_convert(ZoneInfo("Asia/Karachi"))
for field in ("employee_code", "employee_name", "outlet_code", "outlet_name", "outlet_gps_status", "in_out_distance_status"):
    if field not in data:
        data[field] = ""
for field in ("in_outlet_distance_m", "out_outlet_distance_m", "in_out_distance_m", "time_spent_hours"):
    if field not in data:
        data[field] = float("nan")
    data[field] = pd.to_numeric(data[field], errors="coerce")

now_pkt = datetime.now(ZoneInfo("Asia/Karachi")).date()
all_dates = data["in_time_pkt"].dropna().dt.date
start_date = all_dates.min() if len(all_dates) else now_pkt
end_date = max(now_pkt, start_date)

with st.expander("🔎 Filters", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        dates = st.date_input("IN date range (Pakistan time)", value=(start_date, end_date))
        employee_search = st.text_input("Employee code or name", placeholder="Search employee")
    with c2:
        outlet_options = sorted(data["outlet_code"].dropna().astype(str).unique())
        selected_outlets = st.multiselect("Outlets", outlet_options)
        status_options = sorted(data["outlet_gps_status"].dropna().astype(str).unique())
        selected_status = st.multiselect("GPS status", status_options)
    only_incomplete = st.checkbox("Show incomplete visits only")

filtered = data.copy()
if isinstance(dates, (list, tuple)) and len(dates) == 2:
    filtered = filtered.loc[filtered["in_time_pkt"].dt.date.between(dates[0], dates[1])]
if employee_search.strip():
    search = employee_search.strip()
    mask = (filtered["employee_code"].astype(str).str.contains(search, case=False, regex=False, na=False)
            | filtered["employee_name"].astype(str).str.contains(search, case=False, regex=False, na=False))
    filtered = filtered.loc[mask]
if selected_outlets:
    filtered = filtered.loc[filtered["outlet_code"].astype(str).isin(selected_outlets)]
if selected_status:
    filtered = filtered.loc[filtered["outlet_gps_status"].astype(str).isin(selected_status)]
complete = filtered["in_time"].notna() & filtered["out_time"].notna()
if only_incomplete:
    filtered = filtered.loc[~complete].copy()
    complete = filtered["in_time"].notna() & filtered["out_time"].notna()
mismatch = filtered["outlet_gps_status"].astype(str).str.casefold().eq("mismatch")

metrics = [
    ("Visits", len(filtered)), ("Completed", int(complete.sum())),
    ("Incomplete", int((~complete).sum())), ("GPS mismatches", int(mismatch.sum())),
    ("Unique employees", filtered["employee_code"].nunique())]
for row_start in (0, 3):
    items = metrics[row_start:row_start+3]
    cols = st.columns(len(items))
    for col, (name, value) in zip(cols, items):
        col.metric(name, value)

# PKT-readable copy, including all fields returned by the database view.
report = filtered.copy()
for field in ("in_time_pkt", "out_time_pkt"):
    report[field] = report[field].dt.strftime("%d %b %Y, %I:%M:%S %p").fillna("—")
report["visit_status"] = complete.map({True:"Completed", False:"Incomplete"})
preferred = ["employee_code", "employee_name", "outlet_code", "outlet_name", "visit_status",
             "in_time_pkt", "out_time_pkt", "time_spent_hhmmss", "time_spent_hours",
             "in_outlet_distance_m", "out_outlet_distance_m", "in_out_distance_m",
             "in_out_distance_status", "outlet_gps_status", "in_accuracy_m", "out_accuracy_m", "visit_id",
             "Device ID", "Android ID Hash", "Device Manufacturer", "Device Model",
             "Distinct Employees on Device", "Distinct Employees on Android ID", "Device Audit Status"]
# Include any latitude/longitude fields if present in the V1.2 SQL view.
geo_fields = [c for c in report.columns if any(word in c.lower() for word in ("latitude", "longitude", "_lat", "_lon", "_lng"))]
preferred += [c for c in geo_fields if c not in preferred]
shown = report[[c for c in preferred if c in report.columns]].copy()
rename = {"employee_code":"Employee code", "employee_name":"Employee name", "outlet_code":"Outlet code",
          "outlet_name":"Outlet name", "visit_status":"Visit status", "in_time_pkt":"IN (PKT)",
          "out_time_pkt":"OUT (PKT)", "time_spent_hhmmss":"Time spent (HH:MM:SS)",
          "time_spent_hours":"Time spent (hours)", "in_outlet_distance_m":"IN → outlet (m)",
          "out_outlet_distance_m":"OUT → outlet (m)", "in_out_distance_m":"IN → OUT (m)",
          "in_out_distance_status":"IN/OUT GPS status", "outlet_gps_status":"Outlet GPS status",
          "in_accuracy_m":"IN accuracy (m)", "out_accuracy_m":"OUT accuracy (m)", "visit_id":"Visit ID"}
shown = shown.rename(columns=rename)

st.subheader("📊 Management performance summary — V2.0")
st.caption("Compliance is based on recorded GPS distances. Missing GPS distances are shown separately, "
           "not assumed compliant. All figures respect the attendance filters.")
if not filtered.empty:
    overview = filtered.copy()
    overview["completed_visit"] = overview["in_time"].notna() & overview["out_time"].notna()
    overview["in_distance_value"] = pd.to_numeric(overview["in_outlet_distance_m"], errors="coerce")
    overview["out_distance_value"] = pd.to_numeric(overview["out_outlet_distance_m"], errors="coerce")
    overview["gps_violation"] = ((overview["in_distance_value"] > 1500) |
                                  (overview["out_distance_value"] > 1500))
    overview["gps_unverified"] = overview["in_distance_value"].isna() | overview["out_distance_value"].isna()
    overview["gps_compliant"] = (~overview["gps_violation"]) & (~overview["gps_unverified"])
    mg1,mg2,mg3 = st.columns(3)
    mg1.metric("GPS compliant visits", int(overview["gps_compliant"].sum()))
    mg2.metric("GPS violations", int(overview["gps_violation"].sum()))
    mg3.metric("GPS unverified", int(overview["gps_unverified"].sum()))
    grouped = overview.groupby(["outlet_code","outlet_name"], dropna=False).agg(
        visits=("employee_code","size"),
        completed=("completed_visit","sum"),
        incomplete=("completed_visit",lambda a:int((~a).sum())),
        gps_compliant=("gps_compliant","sum"),
        gps_violations=("gps_violation","sum"),
        gps_unverified=("gps_unverified","sum"),
        unique_employees=("employee_code","nunique")
    ).reset_index()
    grouped["GPS compliance (%)"] = (100*grouped["gps_compliant"]/grouped["visits"]).round(1)
    grouped["Completion (%)"] = (100*grouped["completed"]/grouped["visits"]).round(1)
    grouped = grouped.sort_values(["gps_violations","incomplete","visits"],ascending=[False,False,False])
    st.dataframe(grouped, use_container_width=True, hide_index=True)
    summary_buffer = BytesIO()
    with pd.ExcelWriter(summary_buffer, engine="openpyxl") as writer:
        grouped.to_excel(writer, sheet_name="Outlet Management", index=False)
        writer.sheets["Outlet Management"].freeze_panes="A2"
    st.download_button("⬇️ Download management summary (Excel)",summary_buffer.getvalue(),
        file_name=f"CCD_Management_Summary_{now_pkt.isoformat()}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
else:
    st.info("No visits match the filters.")

st.subheader("👤 Employee-wise attendance")
if filtered.empty:
    st.info("No visits match the selected filters.")
else:
    employee_summary = filtered.groupby(["employee_code", "employee_name"], dropna=False).agg(
        visits=("outlet_code", "size"), completed=("out_time", lambda s: int(s.notna().sum())),
        total_hours=("time_spent_hours", "sum"), gps_mismatches=("outlet_gps_status", lambda s: int(s.astype(str).str.casefold().eq("mismatch").sum()))
    ).reset_index().sort_values("visits", ascending=False)
    employee_summary["total_hours"] = employee_summary["total_hours"].round(2)
    st.dataframe(employee_summary, use_container_width=True, hide_index=True)

st.subheader("📋 Visit details")
st.caption("All times shown in PKT (UTC+05:00); distances in metres. Scroll tables horizontally on mobile.")
st.dataframe(shown, use_container_width=True, hide_index=True)
if not filtered.empty:
    st.markdown("**Mobile visit cards**")
    max_cards = st.select_slider("Cards to show", options=[5,10,20,50], value=10)
    for _, r in report.head(max_cards).iterrows():
        with st.container(border=True):
            st.markdown(f"**{str(r.get('employee_name',''))}** · `{str(r.get('employee_code',''))}`")
            st.caption(f"Outlet {r.get('outlet_code','')} — {r.get('outlet_name','')} | {r.get('visit_status','')}")
            st.write(f"**IN:** {r.get('in_time_pkt','—')}  |  **OUT:** {r.get('out_time_pkt','—')}")
            st.write(f"**Time spent:** {r.get('time_spent_hhmmss','—')}  |  **GPS:** {r.get('outlet_gps_status','—')}")
            st.write(f"**Outlet distance (IN / OUT):** {r.get('in_outlet_distance_m',float('nan'))} m / {r.get('out_outlet_distance_m',float('nan'))} m")
            st.write(f"**IN → OUT distance:** {r.get('in_out_distance_m',float('nan'))} m")

# V1.5: selected employee history, using exactly the same filtered data as the main report.
st.subheader("🕘 Employee attendance history")
if filtered.empty:
    st.info("No employee visits available for the selected filters.")
else:
    people = (filtered[["employee_code", "employee_name"]].drop_duplicates()
              .fillna("").astype(str).sort_values(["employee_name", "employee_code"]))
    person_labels = {f"{r.employee_code} — {r.employee_name}": (r.employee_code, r.employee_name)
                     for r in people.itertuples(index=False)}
    chosen_label = st.selectbox("Select an employee to view attendance history", list(person_labels))
    chosen_code, chosen_name = person_labels[chosen_label]
    history_mask = (filtered["employee_code"].astype(str).eq(chosen_code) &
                    filtered["employee_name"].astype(str).eq(chosen_name))
    history = shown.loc[history_mask].copy()
    st.metric("Visits for selected employee", len(history))
    st.dataframe(history, use_container_width=True, hide_index=True)
    history_buf = BytesIO()
    with pd.ExcelWriter(history_buf, engine="openpyxl") as writer:
        history.to_excel(writer, sheet_name="Employee History", index=False)
    st.download_button("⬇️ Download selected employee history", history_buf.getvalue(),
        file_name=f"CCD_Employee_{chosen_code}_History.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True)

st.subheader("🗺️ Visit GPS map — V2.0")
st.caption("Select one visit to compare its actual outlet, GPS IN and GPS OUT coordinates. Lines connect available recorded points only; they do not represent travel routes.")

def find_geo_pair(columns, prefixes):
    names = {str(c).lower(): c for c in columns}
    for prefix in prefixes:
        for lat_suffix, lon_suffix in (("lat", "lon"), ("latitude", "longitude"),
                                       ("lat", "lng"), ("latitude", "lng")):
            a, b = prefix + lat_suffix, prefix + lon_suffix
            if a in names and b in names:
                return names[a], names[b]
    return None

geo_roles = [
    ("Registered outlet", ["outlet_", "station_", "site_"], [0, 150, 95]),
    ("GPS IN", ["in_", "gps_in_", "in_gps_"], [30, 105, 225]),
    ("GPS OUT", ["out_", "gps_out_", "out_gps_"], [225, 55, 65]),
]
geo_pairs = [(label, find_geo_pair(filtered.columns, prefixes), rgb)
             for label, prefixes, rgb in geo_roles]
if filtered.empty:
    st.info("No visits match the filters. Expand the date range or clear filters to see the map.")
elif not any(pair for _, pair, _ in geo_pairs):
    st.info("Map unavailable: the Supabase attendance_visit_summary view does not expose outlet/IN/OUT coordinate pairs. The rest of the dashboard is unaffected.")
else:
    # Keep each visit independent: never connect different employees' points.
    candidates = filtered.reset_index(drop=True).copy()
    def visit_label(i):
        r = candidates.iloc[i]
        t = r.get("in_time_pkt")
        when = t.strftime("%d %b %Y %I:%M %p") if pd.notna(t) else "No IN time"
        return f"{i+1}. {r.get('employee_name','')} ({r.get('employee_code','')}) · Outlet {r.get('outlet_code','')} · {when}"
    selected_idx = st.selectbox("Select visit to map", list(range(len(candidates))),
                                format_func=visit_label, key="gps_map_visit")
    visit = candidates.iloc[selected_idx]
    # V1.2 reporting view exposes IN/OUT coordinates, but may omit outlet coordinates.
    # Retrieve the registered outlet location from the outlet master (read-only, server-side).
    @st.cache_data(ttl=300, show_spinner=False)
    def registered_outlet_coordinates(outlet_code):
        headers = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
        response = requests.get(
            f"{BASE}/rest/v1/outlets",
            headers=headers,
            params={"select": "code,name,latitude,longitude",
                    "code": f"eq.{outlet_code}", "limit": 1},
            timeout=20)
        response.raise_for_status()
        records = response.json()
        return records[0] if records else None

    pts = []
    for label, pair, rgb in geo_pairs:
        if not pair:
            continue
        lat = pd.to_numeric(visit.get(pair[0]), errors="coerce")
        lon = pd.to_numeric(visit.get(pair[1]), errors="coerce")
        if pd.notna(lat) and pd.notna(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
            pts.append({"lat":float(lat), "lon":float(lon), "role":label, "color":rgb,
                        "coordinates":f"{float(lat):.6f}, {float(lon):.6f}",
                        "employee":str(visit.get("employee_name", "")),
                        "outlet":str(visit.get("outlet_code", ""))})

    # Fill the outlet marker from the authoritative outlets table when the view omits it.
    if not any(p["role"] == "Registered outlet" for p in pts):
        try:
            master = registered_outlet_coordinates(str(visit.get("outlet_code", "")).strip())
            if master:
                lat = pd.to_numeric(master.get("latitude"), errors="coerce")
                lon = pd.to_numeric(master.get("longitude"), errors="coerce")
                if pd.notna(lat) and pd.notna(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                    pts.insert(0, {"lat":float(lat), "lon":float(lon),
                                   "role":"Registered outlet", "color":[0,150,95],
                                   "coordinates":f"{float(lat):.6f}, {float(lon):.6f}",
                                   "employee":str(visit.get("employee_name","")),
                                   "outlet":str(visit.get("outlet_code",""))})
        except Exception as exc:
            st.warning(f"Could not retrieve registered outlet coordinates from Outlet Master: {exc}")

    if not pts:
        st.warning("No valid GPS coordinates are available for this visit.")
    else:
        from math import log2, cos, radians, asin, sqrt
        by_role = {p["role"]: p for p in pts}
        focus_choices = ["Show all locations"]
        if "Registered outlet" in by_role:
            focus_choices.append("Focus on outlet")
        if "GPS IN" in by_role or "GPS OUT" in by_role:
            focus_choices.append("Focus on employee")
        mode = st.radio("Map view", focus_choices, horizontal=True, key="gps_focus_v20")

        # Zoom-to-fit uses longitude corrected for latitude, with conservative
        # padding for narrow mobile screens. Do not infer missing locations.
        def fit_view(points):
            lats = [p["lat"] for p in points]
            lons = [p["lon"] for p in points]
            midlat = (min(lats) + max(lats)) / 2
            midlon = (min(lons) + max(lons)) / 2
            lat_extent = max(lats) - min(lats)
            lon_extent = (max(lons) - min(lons)) * max(0.15, cos(radians(midlat)))
            extent = max(lat_extent, lon_extent)
            # ~300 px usable map width on narrow mobile screens.
            zoom = max(3.0, min(16.5, log2(0.25 / max(extent, 0.00025)) + 8.0))
            return pdk.ViewState(latitude=midlat, longitude=midlon, zoom=zoom, pitch=0)

        if mode == "Focus on outlet":
            visible = [by_role["Registered outlet"]]
            view = pdk.ViewState(latitude=visible[0]["lat"], longitude=visible[0]["lon"], zoom=15, pitch=0)
        elif mode == "Focus on employee":
            visible = [by_role[x] for x in ("GPS IN","GPS OUT") if x in by_role]
            view = fit_view(visible)
        else:
            visible = pts
            view = fit_view(pts)

        links = []
        for first, second, color in [
            ("Registered outlet", "GPS IN", [30,105,225]),
            ("Registered outlet", "GPS OUT", [225,55,65]),
            ("GPS IN", "GPS OUT", [100,100,100])]:
            if first in by_role and second in by_role:
                p, q = by_role[first], by_role[second]
                links.append({"source":[p["lon"],p["lat"]],
                              "target":[q["lon"],q["lat"]], "color":color})
        # V2.0: visually group nearby IN/OUT points at wide-area zoom.
        # The grouped marker is a display-only midpoint, never a replacement
        # for the true GPS coordinates stored in Supabase.
        from math import sin
        def gps_distance_m(a, b):
            dlat = radians(b["lat"] - a["lat"])
            dlon = radians(b["lon"] - a["lon"])
            h = sin(dlat / 2)**2 + cos(radians(a["lat"])) * cos(radians(b["lat"])) * sin(dlon / 2)**2
            return 6371000 * 2 * asin(min(1.0, sqrt(max(0.0, h))))

        close_pair = ("GPS IN" in by_role and "GPS OUT" in by_role and
                      gps_distance_m(by_role["GPS IN"], by_role["GPS OUT"]) <= 100)
        group_on_wide = close_pair and mode == "Show all locations"
        show_cluster = st.checkbox(
            "Group nearby IN/OUT markers on overview map",
            value=True, disabled=not group_on_wide,
            help="Groups IN and OUT only in Show all locations when they are within 100 m. "
                 "Focus on employee always shows the true separate GPS points.",
            key="gps_cluster_v20"
        ) if group_on_wide else False

        if show_cluster:
            in_pt, out_pt = by_role["GPS IN"], by_role["GPS OUT"]
            midpoint = {"lat": (in_pt["lat"] + out_pt["lat"]) / 2,
                        "lon": (in_pt["lon"] + out_pt["lon"]) / 2,
                        "role": "GPS IN + OUT (grouped)",
                        "color": [130, 75, 190],
                        "coordinates": "Tap Focus on employee to see both actual GPS positions",
                        "employee": in_pt["employee"], "outlet": in_pt["outlet"]}
            display_points = [p for p in pts if p["role"] not in ("GPS IN", "GPS OUT")] + [midpoint]
            display_links = []
            if "Registered outlet" in by_role:
                outlet = by_role["Registered outlet"]
                display_links.append({
                    "source": [outlet["lon"], outlet["lat"]],
                    "target": [midpoint["lon"], midpoint["lat"]],
                    "color": [130, 75, 190]})
            st.info("IN and OUT are grouped on this overview because they are close together. "
                    "Choose **Focus on employee** to inspect both actual GPS positions.")
        else:
            display_points = pts
            display_links = links

        layers = []
        if display_links:
            layers.append(pdk.Layer("LineLayer", data=pd.DataFrame(display_links),
                get_source_position="source", get_target_position="target",
                get_color="color", get_width=3, width_min_pixels=2))
        layers.append(pdk.Layer("ScatterplotLayer", data=pd.DataFrame(display_points),
            get_position="[lon, lat]", get_fill_color="color",
            get_radius=65, radius_min_pixels=8, radius_max_pixels=18,
            pickable=True, stroked=True, get_line_color=[255,255,255], line_width_min_pixels=2))
        st.pydeck_chart(pdk.Deck(
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
            initial_view_state=view, layers=layers,
            tooltip={"html":"<b>{role}</b><br/>{coordinates}<br/>Employee: {employee}<br/>Outlet: {outlet}"}),
            use_container_width=True, key=f"ccd_gps_map_v20_{mode.replace(' ','_')}_{int(show_cluster)}")
        st.markdown("🟢 **Registered outlet** · 🔵 **GPS IN** · 🔴 **GPS OUT**" + (" · 🟣 **Grouped IN/OUT**" if show_cluster else ""))
        for p in pts:
            st.write(f"**{p['role']}:** `{p['coordinates']}`")

        def haversine(a, b):
            dlat = radians(b["lat"] - a["lat"])
            dlon = radians(b["lon"] - a["lon"])
            z = sin_half(dlat)**2 + cos(radians(a["lat"])) * cos(radians(b["lat"])) * sin_half(dlon)**2
            return 6371000 * 2 * asin(min(1.0, sqrt(max(0.0, z))))
        def sin_half(x):
            from math import sin
            return sin(x / 2)

        if "Registered outlet" in by_role:
            for role in ("GPS IN", "GPS OUT"):
                if role in by_role:
                    st.caption(f"Outlet → {role}: {haversine(by_role['Registered outlet'], by_role[role]):,.1f} m (straight-line GPS distance)")
        else:
            st.warning("Registered outlet GPS not available in reporting view or Outlet Master. Verify its master coordinates.")

        def distance_text(name):
            v = pd.to_numeric(visit.get(name), errors="coerce")
            return f"{v:,.1f} m" if pd.notna(v) else "Unavailable"
        st.write(f"**IN → outlet:** {distance_text('in_outlet_distance_m')}  |  **OUT → outlet:** {distance_text('out_outlet_distance_m')}")
        st.write(f"**IN → OUT:** {distance_text('in_out_distance_m')}  |  **GPS status:** {visit.get('outlet_gps_status','—')}")
        st.caption("Connecting lines are straight-line comparisons, not travel routes. Switch map view to inspect distant locations.")
st.subheader("🏪 Outlet-wise visits")
if not filtered.empty:
    outlet_report = filtered.groupby(["outlet_code", "outlet_name"], dropna=False).agg(
        visits=("employee_code", "size"), gps_mismatches=("outlet_gps_status", lambda s: int(s.astype(str).str.casefold().eq("mismatch").sum())),
        avg_time_hours=("time_spent_hours", "mean")
    ).reset_index().sort_values("visits", ascending=False)
    outlet_report["avg_time_hours"] = outlet_report["avg_time_hours"].round(2)
    st.dataframe(outlet_report, use_container_width=True, hide_index=True)
    st.bar_chart(outlet_report.set_index("outlet_code")["visits"])
else:
    outlet_report = pd.DataFrame(columns=["outlet_code", "outlet_name", "visits", "gps_mismatches", "avg_time_hours"])

st.subheader("🚨 GPS exception monitoring — V2.0")
st.caption("An exception occurs when the recorded IN or OUT location is more than 1,500 metres from the registered outlet. "
           "Distances are straight-line GPS measurements, not road distances. Uses the selected date, employee and outlet filters.")
threshold_m = 1500.0
in_distance = pd.to_numeric(filtered["in_outlet_distance_m"], errors="coerce")
out_distance = pd.to_numeric(filtered["out_outlet_distance_m"], errors="coerce")
in_exceeds = in_distance > threshold_m
out_exceeds = out_distance > threshold_m
exception_mask = in_exceeds | out_exceeds
missing_distances = in_distance.isna() & out_distance.isna()
exception_frame = filtered.loc[exception_mask].copy()
exception_frame["IN exception"] = in_exceeds.loc[exception_mask].map({True: "Yes", False: "No"})
exception_frame["OUT exception"] = out_exceeds.loc[exception_mask].map({True: "Yes", False: "No"})
exception_frame["Maximum deviation (m)"] = pd.concat(
    [in_distance.loc[exception_mask], out_distance.loc[exception_mask]], axis=1
).max(axis=1).round(1)
exception_frame["Deviation (km)"] = (exception_frame["Maximum deviation (m)"] / 1000).round(2)
exception_frame["Exception type"] = [
    "IN and OUT" if both_in and both_out else ("IN only" if both_in else "OUT only")
    for both_in, both_out in zip(in_exceeds.loc[exception_mask], out_exceeds.loc[exception_mask])
]
exception_frame["IN time (PKT)"] = exception_frame["in_time_pkt"].dt.strftime("%d %b %Y %I:%M:%S %p").fillna("—")
exception_frame["OUT time (PKT)"] = exception_frame["out_time_pkt"].dt.strftime("%d %b %Y %I:%M:%S %p").fillna("—")
exception_frame = exception_frame.sort_values("Maximum deviation (m)", ascending=False)

c1, c2, c3 = st.columns(3)
c1.metric("Exception visits", len(exception_frame))
c2.metric("IN violations", int(in_exceeds.sum()))
c3.metric("OUT violations", int(out_exceeds.sum()))
if missing_distances.any():
    st.warning(f"{int(missing_distances.sum())} visit(s) have neither IN nor OUT outlet-distance data; "
               "these cannot be classified as compliant or non-compliant.")
if not exception_frame.empty:
    types = st.multiselect("Exception type", ["IN only", "OUT only", "IN and OUT"],
                           default=["IN only", "OUT only", "IN and OUT"], key="exception_types_v20")
    minimum_km = st.number_input("Minimum deviation to display (km)", min_value=1.5,
                                 max_value=10000.0, value=1.5, step=0.5,
                                 key="exception_minimum_v20")
    visible_exceptions = exception_frame.loc[
        exception_frame["Exception type"].isin(types)
        & (exception_frame["Maximum deviation (m)"] > minimum_km * 1000 - 0.00001)
    ].copy()
    exception_columns = {
        "employee_code": "Employee code", "employee_name": "Employee name",
        "outlet_code": "Outlet code", "outlet_name": "Outlet name",
        "IN time (PKT)": "IN (PKT)", "OUT time (PKT)": "OUT (PKT)",
        "in_outlet_distance_m": "IN → outlet (m)",
        "out_outlet_distance_m": "OUT → outlet (m)",
        "Exception type": "Exception type",
        "Maximum deviation (m)": "Maximum deviation (m)",
        "Deviation (km)": "Deviation (km)",
        "outlet_gps_status": "Reported GPS status", "visit_id": "Visit ID"
    }
    exceptions = visible_exceptions[
        [col for col in exception_columns if col in visible_exceptions.columns]
    ].rename(columns=exception_columns)
    st.dataframe(exceptions, use_container_width=True, hide_index=True)
    if not exceptions.empty:
        exception_buffer = BytesIO()
        with pd.ExcelWriter(exception_buffer, engine="openpyxl") as writer:
            exceptions.to_excel(writer, sheet_name="GPS Exceptions", index=False)
            worksheet = writer.sheets["GPS Exceptions"]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
        st.download_button("⬇️ Download GPS exceptions (Excel)",
                           data=exception_buffer.getvalue(),
                           file_name=f"CCD_GPS_Exceptions_{now_pkt.isoformat()}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
else:
    exceptions = pd.DataFrame(columns=[
        "Employee code", "Employee name", "Outlet code", "Outlet name",
        "IN (PKT)", "OUT (PKT)", "IN → outlet (m)", "OUT → outlet (m)",
        "Exception type", "Maximum deviation (m)", "Deviation (km)",
        "Reported GPS status", "Visit ID"
    ])
    st.success("No GPS exceptions above 1.5 km in the selected visits.")

st.subheader("📱 Shared Device Attendance Audit")
st.caption("Device ID and hashed Android ID are audit signals, not IMEI or proof of impersonation. Reinstalling, resetting, or signing changes can alter identifiers. Restrict report access.")
shared_visits = filtered.loc[filtered["Device Audit Status"].isin(["Review — shared device", "Review — shared Android ID", "IN/OUT device mismatch"])].copy()
st.metric("Visits requiring device review (selected filters)", len(shared_visits))
if not shared_visits.empty:
    audit_cols = [c for c in ["employee_code", "employee_name", "outlet_code", "visit_id", "Device ID", "Android ID Hash", "Device Manufacturer", "Device Model", "Distinct Employees on Device", "Distinct Employees on Android ID", "Device Audit Status", "in_time_pkt", "out_time_pkt"] if c in shared_visits.columns]
    st.dataframe(shared_visits[audit_cols], use_container_width=True, hide_index=True)
else:
    st.info("No shared-device flags among selected visits. Older-app records without a Device ID cannot be assessed.")

@st.cache_data(show_spinner=False)
def build_excel(visits_json, outlet_json, employee_json, exception_json, audit_json):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, content in [("Employee Visits", visits_json), ("Outlet Summary", outlet_json),
                              ("Employee Summary", employee_json), ("GPS Exceptions", exception_json), ("Device Audit", audit_json)]:
            frame = pd.read_json(BytesIO(content.encode()), orient="records")
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for col in sheet.columns:
                letter = col[0].column_letter
                sheet.column_dimensions[letter].width = min(36, max(13, max(len(str(cell.value or "")) for cell in list(col)[:150]) + 2))
    return buf.getvalue()

employee_export = employee_summary if not filtered.empty else pd.DataFrame(columns=["employee_code","employee_name","visits","completed","total_hours","gps_mismatches"])
excel = build_excel(shown.to_json(orient="records"), outlet_report.to_json(orient="records"),
                    employee_export.to_json(orient="records"), exceptions.to_json(orient="records"),
                    shared_visits.to_json(orient="records", date_format="iso"))
st.download_button("⬇️ Download Excel (5 sheets)", excel, file_name=f"CCD_Attendance_Device_Audit_V2_8_{now_pkt.isoformat()}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary", use_container_width=True)
st.caption("Attendance reporting is read-only. Outlet Master edits require administrator confirmation. Never put server secrets in GitHub.")
