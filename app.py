# CineMind • Render edition
import gradio as gr
import pandas as pd
import numpy as np
import html, heapq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB

# Load the dataset placed beside this app.py file
from pathlib import Path
DATA_PATH = Path(__file__).parent / "CineMind_Expanded.csv"
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "CineMind_Expanded.csv was not found. Upload it beside app.py in the repository."
    )
df = pd.read_csv(DATA_PATH)
assert (df.Language == "Telugu").sum() >= 2785, "Please upload the correct CineMind_Expanded.csv"
print("Total movies:", len(df))
print(df.Language.value_counts())


# 5. Keep only films that meet every selected constraint.
def filter_movies(language, genre, mood, rating, minutes):
    films = df if not minutes else df[df.Duration <= minutes]
    if language != "Any":
        films = films[films.Language == language]
    for column, value in [("Genre", genre), ("Mood", mood)]:
        if value != "Any":
            films = films[films[column].str.contains(value, regex=False)]
    if rating > 0:
        films = films[films.Rating >= rating]
    return films

# 6. Compare only selected movies with candidates. No giant similarity table.
text = df.Genre + " " + df.Mood + " " + df.Language
X = TfidfVectorizer().fit_transform(text)

from urllib.parse import quote_plus

# 1. Website colours and poster layout
css = """
.gradio-container {max-width:1300px!important;margin:auto!important}
.cm-head {display:flex;justify-content:space-between;align-items:center;padding:10px 0 18px}
.cm-head strong {font-size:26px;letter-spacing:-1px}
.cm-head span {color:#ab83ff}
.cm-hero {border-radius:20px;padding:42px 5%;background:linear-gradient(90deg,#0b0817 2%,#110f20dd 32%,transparent 95%),url('https://image.tmdb.org/t/p/w1280/77GGKq6Ixq6ZiqBM6XcPZgQmiN2.jpg') center 38%/cover,#341c53;color:white}
.cm-hero h1 {color:white!important;font-size:clamp(52px,7vw,88px)!important;margin:8px 0;letter-spacing:8px}
.cm-hero p {max-width:380px;color:#eee!important;line-height:1.5}
.cm-hero b {color:#d8c0ff;letter-spacing:2px;font-size:13px}
.cm-card {background:#181624;color:white;border-radius:14px;overflow:hidden;height:100%}
.cm-art {aspect-ratio:2/3;background-size:cover;background-position:center;display:flex;align-items:end}
.cm-art b {background:#090916e6;color:#ffdd87;border-radius:9px;padding:6px 10px;margin:10px}
.cm-info {padding:13px;min-height:150px}
.cm-info strong {display:block;font-size:18px;line-height:1.25;color:white}
.cm-info small {display:block;color:#c4bfd3;font-size:13px;margin:7px 0}
.cm-info em {color:#c6a8ff;font-style:normal;font-size:13px}
.cm-buttons button {font-size:13px!important;padding:6px!important;min-width:0!important}
.cm-buttons {gap:4px!important}
.cm-links {display:flex;flex-wrap:wrap;gap:6px;padding:10px}
.cm-links a,.cm-player button {background:#32294e;color:#eee7ff!important;text-decoration:none!important;padding:10px 8px;border-radius:9px;font-size:14px;flex:1 1 auto;text-align:center;cursor:pointer}
.cm-links a:last-child {flex-basis:100%;background:#6838cc}
.cm-links a:hover,.cm-player button:hover {background:#885ce3}
.cm-hero .cm-links {max-width:370px;padding:12px 0 0}
.cm-player {background:#181624;color:white;padding:18px;border-radius:16px}
.cm-player p {color:#ddd8ef!important;margin:12px 0}
.cm-player input {max-width:100%;padding:10px;background:#292539;border-radius:10px}
"""

trailers = {579974:"NgBoMJy386M", 592898:"AjAe_Q1WZ_8",
            894803:"Ljk6tGZ1l3A", 690957:"HJQftJ9oO9k"}

def media_links(f):
    query = f"{f.Title} {int(f.Year)} {f.Language}"
    youtube = "https://www.youtube.com/results?search_query="
    trailer = youtube + quote_plus(query + " official trailer")
    label = "Find trailer"
    if f.id in trailers:
        trailer = "https://www.youtube.com/watch?v=" + trailers[f.id]
        label = "Watch trailer"
    songs = "https://music.youtube.com/search?q=" + quote_plus(query + " original soundtrack")
    watch = "https://www.justwatch.com/in/search?q=" + quote_plus(f.Title)
    if f.id == 579974:
        watch = "https://www.justwatch.com/in/movie/roudram-ranam-rudhiram"
    return f"""
    <div class="cm-links">
      <a href="{trailer}" target="_blank" rel="noopener noreferrer">▶ {label}</a>
      <a href="{songs}" target="_blank" rel="noopener noreferrer">♫ Find songs</a>
      <a href="{watch}" target="_blank" rel="noopener noreferrer">Where to watch · India</a>
    </div>"""

player_html = """
<div class="cm-player">
  <strong>My cinema</strong>
  <p>Select a film or song you own or have permission to play. MP4 and MP3 are good starting formats.</p>
  <input type="file" accept="video/*,audio/*" aria-label="Choose local media">
  <button type="button">Close file</button>
  <p role="status">Your file stays on this device.</p>
  <video controls playsinline style="display:none;width:100%;max-height:65vh;background:black"></video>
  <audio controls style="display:none;width:100%"></audio>
</div>"""

player_js = """
const root = element.querySelector('.cm-player');
const input = root.querySelector('input');
const status = root.querySelector('[role=status]');
const video = root.querySelector('video');
const audio = root.querySelector('audio');
let url;
function clearMedia(){
  for(const p of [video,audio]){
    p.pause(); p.removeAttribute('src'); p.load(); p.style.display='none';
  }
  if(url) URL.revokeObjectURL(url);
  url=null;
}
input.addEventListener('change',()=>{
  const file=input.files[0];
  if(!file) return;
  clearMedia();
  const p=file.type.startsWith('audio/') ? audio : video;
  url=URL.createObjectURL(file);
  p.src=url; p.style.display='block';
  status.textContent=file.name+' · Press play to start.';
  p.onerror=()=>{status.textContent='This format could not be played. Try MP4 or MP3.'};
});
root.querySelector('button').onclick=()=>{
  clearMedia(); input.value=''; status.textContent='File closed.';
};
"""

def card(i, seed, votes):
    f = df.loc[i]
    poster = "linear-gradient(135deg,#6b43ac,#172745)"
    if pd.notna(f.Poster) and str(f.Poster).startswith("/") and str(f.Poster)[1:].replace(".","").isalnum():
        poster = f"url(https://image.tmdb.org/t/p/w342{html.escape(f.Poster)}), " + poster
    stars = "Unrated" if pd.isna(f.Rating) else f"★ {f.Rating:.1f}"
    length = "" if pd.isna(f.Duration) else f" · {int(f.Duration)} min"
    reason = f"{f.Votes:,} ratings" if f.Votes else "Explore this title"
    if i in votes:
        reason = "You liked this" if votes[i] == 1 else "You disliked this"
    elif seed is not None:
        shared = set(f.Genre.split(" | ")) & set(df.at[seed,"Genre"].split(" | "))
        shared.discard("Unknown")
        reason = ("Also " + sorted(shared)[0]) if shared else "Ranked for your preferences"
    elif votes:
        reason = "Ranked with your feedback"
    return f"""
    <div class="cm-card">
      <div class="cm-art" style="background-image:{poster}"><b>{stars}</b></div>
      <div class="cm-info"><strong>{html.escape(f.Title)}</strong>
      <small>{int(f.Year)} · {f.Language}{length}</small>
      <small>{html.escape(f.Genre)}</small><em>{html.escape(reason)}</em></div>
      {media_links(f)}
    </div>"""

def rank(pool, seed, votes):
    likes = [i for i in votes if votes[i] == 1]
    dislikes = [i for i in votes if votes[i] == -1]
    candidates = X[pool.index]
    def similarity(ids):
        if not ids:
            return 0
        profile = np.asarray(X[ids].mean(axis=0))
        return cosine_similarity(profile, candidates).ravel()

    taste = similarity(likes) - similarity(dislikes)
    if seed is not None:
        taste = 0.8 * similarity([seed]) + 0.2 * taste
    probability = 0.5
    if likes and dislikes:
        model = MultinomialNB()
        model.fit(X[likes + dislikes], [1]*len(likes) + [0]*len(dislikes))
        probability = model.predict_proba(candidates)[:, 1]
    quality = (pool.Rating.fillna(6)*pool.Votes + 60)/(pool.Votes+10)
    score = 0.5*taste + 0.3*probability + 0.2*quality/10
    return pool.assign(Score=score).sort_values(["Score","Votes"],ascending=False)

def fresh():
    return dict(votes={}, saved=[], shown=[], seed=None, page=0, mode="Discover", query="")

def show(state, language, genre, mood, rating, minutes):
    mode, seed, votes = state["mode"], state["seed"], state["votes"]
    title = "Discover · Top picks for you"
    if mode == "Search":
        q = state["query"].strip().lower()
        names = df.Title.str.lower()
        pool = df[names.str.contains(q, regex=False, na=False)]
        pool = pool.assign(exact=names.loc[pool.index].eq(q)).sort_values(["exact","Votes"],ascending=False)
        title = "Title search · All languages"
    elif mode == "My List":
        pool = df.loc[state["saved"][::-1]]
        title = "My List · Saved films"
    elif mode == "History":
        pool = df.loc[list(reversed(votes))]
        title = "History · Rated movies"
    else:
        pool = filter_movies(language, genre, mood, rating, minutes)
        pool = pool.drop(index=list(votes)+[seed], errors="ignore")
        if seed is not None:
            title = "More like " + df.at[seed,"Title"]
        if len(pool):
            pool = rank(pool,seed,votes)
    pages = max(1,(len(pool)+9)//10)
    page = max(0,min(state["page"],pages-1))
    state["page"] = page
    ids = pool.index[page*10:page*10+10].tolist()
    state["shown"] = ids
    message = f"### {title} · {len(pool):,} films\nPage {page+1} of {pages} · {len(votes)} rated · {len(state['saved'])} saved"
    if not ids:
        message += "\n\n" + {"History":"No ratings yet. Go to Discover and press Like or Dislike under a movie. Opening trailers does not count as a rating.", "My List":"Your list is empty. Go to Discover and press Save under any movie.", "Search":"Try part of the title."}.get(mode,"Try Any mood, 0 rating and 0 minutes.")
    updates = [state,message,gr.update(interactive=page>0),gr.update(interactive=page+1<pages)]
    active = mode if mode in ("My List","History") else "Discover"
    updates.append(gr.update(visible=active=="Discover"))
    for name, label in [("Discover","Discover"), ("My List",f"My List ({len(state['saved'])})"), ("History",f"History ({len(votes)})")]:
        updates.append(gr.update(value=label,variant="primary" if active==name else "secondary"))
    for j in range(10):
        if j >= len(ids):
            updates.extend([gr.update(visible=False),"","Save"])
        else:
            i = ids[j]
            updates.extend([gr.update(visible=True),card(i,seed,votes),"Saved ✓" if i in state["saved"] else "Save"])
    return updates

def handler(action, position=None):
    def run(state, query, language, genre, mood, rating, minutes):
        if position is not None and position >= len(state["shown"]):
            return show(state,language,genre,mood,rating,minutes)
        previous = state["page"]
        state["page"] = 0
        if action == "Search":
            state["query"] = query
            state["seed"] = None
            state["mode"] = "Search" if query.strip() else "Discover"
        elif action in ["Discover","My List","History"]:
            state["mode"] = action
            state["seed"] = None
        elif action == "Filter":
            state["mode"] = "Discover"
        elif action in ["Previous","Next"]:
            state["page"] = previous + (1 if action=="Next" else -1)
        elif action in ["Similar","RRR"]:
            i = state["shown"][position] if action=="Similar" and position is not None else df.index[df.id==579974][0]
            state["mode"] = "Discover"
            state["seed"] = i
        else:
            i = state["shown"][position]
            state["page"] = previous
            if action=="Save":
                saved = state["saved"]
                if i in saved: saved.remove(i)
                else: saved.append(i)
            else:
                value = 1 if action=="Like" else -1
                votes = state["votes"]
                if votes.get(i)==value: del votes[i]
                else: votes[i]=value
        return show(state,language,genre,mood,rating,minutes)
    return run

def options(col):
    return ["Any"]+sorted(set(" | ".join(df[col].dropna()).split(" | "))-{"Unknown"})

import os, re, time, threading, json
from urllib.request import Request, urlopen

# Only the Supabase publishable key may go into client-side HTML.
project = os.getenv("SUPABASE_URL","").strip().rstrip("/")
public_key = os.getenv("SUPABASE_PUBLISHABLE_KEY","").strip()
accounts = bool(re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co",project)
                and re.fullmatch(r"sb_publishable_[\w-]+",public_key))
account_ui = f"""
<div class="cm-tools" data-url="{project if accounts else ''}" data-key="{public_key if accounts else ''}">
  <div class="cm-line" data-login>
    <input type="email" aria-label="Email" placeholder="Email" autocomplete="username" required>
    <input type="password" aria-label="Password" placeholder="Password" autocomplete="current-password" required>
    <button type="button" data-action="login">Log in</button>
    <button type="button" data-action="signup">Sign up</button>
  </div>
  <div data-member hidden>
    <strong></strong>
    <div class="cm-line">
      <input aria-label="Favourite movie" placeholder="Favourite movie" maxlength="100">
      <button type="button" data-action="save">Save favourite</button>
      <button type="button" data-action="find">Search favourite</button>
      <button type="button" data-action="logout">Log out</button>
    </div>
  </div>
  <small role="status">Use at least 8 characters when signing up. Your favourite is saved to your account.</small>
</div>"""

search_js = """
function searchTitle(title){
  const box=document.querySelector('#cm-query textarea, #cm-query input');
  const button=document.querySelector('button#cm-search, #cm-search button');
  if(!box || !button) return false;
  box.value=title;
  box.dispatchEvent(new Event('input',{bubbles:true}));
  requestAnimationFrame(()=>button.click());
  return true;
}
"""
account_js = search_js + """
const panel=element.querySelector('.cm-tools');
const get=s=>panel.querySelector(s);
const login=get('[data-login]'), member=get('[data-member]');
const email=get('[type=email]'), password=get('[type=password]');
const fav=get('[data-member] input'), msg=get('[role=status]');
let token='',timer;
function reset(message){
  clearTimeout(timer);
  token=''; email.value=''; password.value=''; fav.value='';
  get('strong').textContent=''; member.hidden=true; login.hidden=false;
  msg.textContent=message;
}
async function auth(path,body,method='POST'){
  const headers={'Content-Type':'application/json',apikey:panel.dataset.key};
  if(token) headers.Authorization='Bearer '+token;
  const res=await fetch(panel.dataset.url+'/auth/v1/'+path,{
    method,headers,body:JSON.stringify(body),signal:AbortSignal.timeout(15000)
  });
  if(res.status===429) throw Error('Too many attempts. Please wait and retry.');
  if(!res.ok) throw Error(path==='signup'?'Sign-up failed. Check your email and password or try logging in.':'Check your details and email confirmation, then try again.');
  return res.status===204?{}:res.json();
}
panel.onclick=async e=>{
  const action=e.target.dataset.action;
  if(!action) return;
  const buttons=panel.querySelectorAll('button');
  buttons.forEach(b=>b.disabled=true);
  try {
    if(action==='logout'){
      try {await auth('logout?scope=local'); reset('Logged out.');}
      catch {reset('Signed out here. Server logout could not be confirmed.');}
      return;
    }
    if(action==='save'){
      await auth('user',{data:{cinemind_favourite:fav.value.trim()}},'PUT');
      msg.textContent='Favourite saved to your profile.'; return;
    }
    if(action==='find'){
      msg.textContent=fav.value.trim() && searchTitle(fav.value.trim())?'See results below.':'Enter a title and open Discover first.'; return;
    }
    if(!email.reportValidity() || !password.reportValidity())return;
    if(action==='signup' && password.value.length<8){msg.textContent='Use at least 8 characters.';return;}
    msg.textContent='Please wait…';
    const data=await auth(action==='signup'?'signup':'token?grant_type=password',
      {email:email.value.trim(),password:password.value});
    if(!data.access_token){msg.textContent='Check your email for confirmation, then log in. If already registered, log in.';return;}
    token=data.access_token;
    get('strong').textContent='Signed in as '+data.user.email;
    fav.value=data.user.user_metadata?.cinemind_favourite || '';
    login.hidden=true; member.hidden=false;
    msg.textContent='Your favourite syncs across devices. My List and History stay in this tab. Reloading signs you out.';
    timer=setTimeout(()=>reset('Session expired. Log in again.'),data.expires_in*1000);
  }catch(err){msg.textContent=err.name==='Error'?err.message:'Could not connect. Try again.';}
  finally{password.value='';buttons.forEach(b=>b.disabled=false);}
};
"""
voice_ui = """
<div class="cm-tools"><div class="cm-line">
<button type="button">🎙 Voice search</button>
<small role="status">Say a title in English. Your browser may send audio to its speech service.</small>
</div></div>"""
voice_js = search_js + """
const mic=element.querySelector('button'), info=element.querySelector('[role=status]');
const Speech=window.SpeechRecognition || window.webkitSpeechRecognition;
if(!Speech || !window.isSecureContext){
  mic.disabled=true; info.textContent='Voice unavailable here. Type a title or try Chrome over HTTPS.';
}else{
  let active;
  mic.onclick=()=>{
    if(active){active.abort();return;}
    try{
      const s=active=new Speech();
      s.lang='en-IN'; s.interimResults=false; s.continuous=false;
      mic.textContent='Stop listening'; info.textContent='Listening…';
      s.onresult=e=>{
        const title=e.results[0][0].transcript.trim().replace(/[.?!]+$/,'').replace(/^r[ .-]*r[ .-]*r$/i,'RRR');
        info.textContent=title && searchTitle(title)?'Searching for “'+title+'”':'Please type the title.';
      };
      s.onerror=e=>info.textContent=e.error==='not-allowed'?'Microphone blocked. Allow it or type a title.':'Voice stopped. Try again or type a title.';
      s.onend=()=>{active=null;mic.textContent='🎙 Voice search';if(info.textContent==='Listening…')info.textContent='No speech heard. Try again.';};
      s.start();
    }catch{active=null;mic.textContent='🎙 Voice search';info.textContent='Voice unavailable. Type your title.';}
  };
}
"""
css += """
.cm-tools{padding:10px 0}
.cm-line:not([hidden]){display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.cm-tools input,.cm-tools button{padding:11px 16px;border-radius:10px;color:white;background:#302748;max-width:100%}
.cm-tools button{background:#7039cc;cursor:pointer;font-weight:600}
.cm-tools button:disabled{opacity:.55}
.cm-tools small{display:block;line-height:1.6}
.cm-trends{display:flex;overflow-x:auto;gap:14px;padding:12px 0}
.cm-trends a{flex:0 0 138px;text-decoration:none!important;font-weight:600}
.cm-trends img{width:138px;aspect-ratio:2/3;border-radius:12px;object-fit:cover}
"""
trend_cache = {}
trend_lock = threading.Lock()
def trending(period):
    window = 'week' if period=='This week' else 'day'
    token = os.getenv('TMDB_READ_TOKEN','').strip()
    if not token:
        return '<p>Trending is awaiting setup. <a href="https://www.themoviedb.org/" target="_blank" rel="noopener">Visit TMDB</a></p>'
    with trend_lock:
        now=time.monotonic()
        expires,previous=trend_cache.get(window,(0,''))
        if now<expires:
            return previous
        try:
            req=Request('https://api.themoviedb.org/3/trending/movie/'+window+'?language=en-US',
                        headers={'Authorization':'Bearer '+token,'Accept':'application/json'})
            with urlopen(req,timeout=7) as response:
                items=json.load(response)['results']
            cards=[]
            for item in items[:20]:
                if item.get('adult') or not item.get('title'): continue
                title=html.escape(str(item['title']))
                path=item.get('poster_path') or ''
                img=f'<img alt="" loading="lazy" src="https://image.tmdb.org/t/p/w185{path}">' if re.fullmatch(r'/[a-zA-Z0-9_.-]+',path) else ''
                cards.append(f'<a href="https://www.themoviedb.org/movie/{int(item["id"])}" target="_blank" rel="noopener noreferrer">{img}<br>{len(cards)+1}. {title}</a>')
            if not cards: raise ValueError()
            result='<b>Trending worldwide · TMDB</b><div class="cm-trends">'+''.join(cards)+'</div>'
            trend_cache[window]=(now+900,result)
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            result='<p>Trending is unavailable. Try again shortly.</p>'
            trend_cache[window]=(now+30,result)
        return result

with gr.Blocks(title="CineMind") as demo:
    state = gr.State(fresh())
    gr.HTML(f'<div class="cm-head"><strong><span>▶</span> CineMind</strong><span>{len(df):,} films · {sum(df.Language=="Telugu"):,} Telugu</span></div>')
    with gr.Accordion("Account · Log in or sign up",open=False):
        if accounts:
            gr.HTML(account_ui,js_on_load=account_js,apply_default_css=False)
        else:
            gr.Markdown("Accounts are awaiting setup. You can still browse as a guest.")
    with gr.Row():
        home = gr.Button("Discover",variant="primary")
        saved = gr.Button("My List")
        history = gr.Button("History")
    gr.Markdown("**Discover** movies · **Save** to My List · **Like / Dislike** to add to History")
    with gr.Column() as discover_panel:
        with gr.Accordion("Trending movies · TMDB",open=False) as trend_panel:
            period=gr.Radio(["Today","This week"],value="Today",label="Worldwide")
            strip=gr.HTML()
            trend_panel.expand(trending,period,strip)
            period.change(trending,period,strip)
        gr.HTML("""<div class="cm-hero"><b>TELUGU SPOTLIGHT</b><h1>RRR</h1>\n        2022 · Telugu · Action · Drama\n        <p>Two friends. Two secret missions. A friendship tested by a fight for freedom.</p>""" + media_links(df.loc[df.id==579974].iloc[0]) + "</div>")
        featured = gr.Button("Find movies like RRR",variant="primary")
        with gr.Accordion("My cinema · Play a local movie or song", open=False):
            gr.HTML(value=player_html,js_on_load=player_js,apply_default_css=False)
        gr.Markdown("Trailers open YouTube. Songs open YouTube Music search. JustWatch lists viewing options in India. Availability and subscriptions vary.")
        with gr.Row():
            query = gr.Textbox(elem_id="cm-query",placeholder="Search RRR, Jersey, Bangalore Days…",label="Title search across all languages",scale=4)
            search = gr.Button("Search",scale=1,elem_id="cm-search")
        gr.HTML(voice_ui,js_on_load=voice_js,apply_default_css=False)
        with gr.Row():
            language = gr.Dropdown(options("Language"),value="Telugu",label="Language")
            genre = gr.Dropdown(options("Genre"),value="Any",label="Genre")
            mood = gr.Dropdown(options("Mood"),value="Any",label="Mood")
        with gr.Accordion("Rating and runtime",open=False):
            rating = gr.Slider(0,10,value=0,step=0.5,label="Minimum rating · 0 includes unrated")
            minutes = gr.Slider(0,300,value=0,step=5,label="Maximum minutes · 0 includes unknown")
        apply = gr.Button("Find my movies",variant="primary")
    heading = gr.Markdown()
    with gr.Row():
        prev = gr.Button("Previous")
        nxt = gr.Button("Next")
    inputs = [state,query,language,genre,mood,rating,minutes]
    outputs = [state,heading,prev,nxt,discover_panel,home,saved,history]
    events = []
    for row in range(2):
        with gr.Row():
            for col in range(5):
                with gr.Column(min_width=175) as box:
                    poster = gr.HTML()
                    with gr.Row(elem_classes="cm-buttons"):
                        like = gr.Button("Like",min_width=40)
                        dislike = gr.Button("Dislike",min_width=50)
                    with gr.Row(elem_classes="cm-buttons"):
                        similar = gr.Button("Similar",min_width=55)
                        save = gr.Button("Save",min_width=55)
                outputs.extend([box,poster,save])
                for button,action in [(like,"Like"),(dislike,"Dislike"),(similar,"Similar"),(save,"Save")]:
                    events.append((button,action,row*5+col))
    for button,action,j in events:
        button.click(handler(action,j),inputs,outputs,show_progress="hidden",concurrency_id="navigation",concurrency_limit=1)
    for button,action in [(home,"Discover"),(saved,"My List"),(history,"History"),(search,"Search"),
                          (apply,"Filter"),(prev,"Previous"),(nxt,"Next"),(featured,"RRR")]:
        button.click(handler(action),inputs,outputs,show_progress="hidden",concurrency_id="navigation",concurrency_limit=1)
    query.submit(handler("Search"),inputs,outputs)
    demo.load(handler("Discover"),inputs,outputs,concurrency_id="navigation",concurrency_limit=1)
    gr.Markdown("My List and History last for this session. Repeat a vote to undo it. Mood tags are inferred from genre. Posters via TMDB where available. This product uses the TMDB API but is not endorsed or certified by TMDB.")

demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT","7860")), share=False, css=css, theme=gr.themes.Soft(primary_hue="violet"))

