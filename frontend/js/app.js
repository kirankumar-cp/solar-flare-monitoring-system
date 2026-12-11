(function () {
  "use strict";

  const REFRESH_INTERVAL_MS=60_000;
  let refreshTimer=null, toastTimer=null, selectedRange=24, selectedClass="ALL";
  let latestLive=null, latestHistory=[], latestForecast=null, latestNasaStatus=null, latestDatabase=null;
  const byId=id=>document.getElementById(id);

  function formatTimestamp(value) {
    const date=new Date(value);
    if(!Number.isFinite(date.getTime())) return "Timestamp unavailable";
    return `${new Intl.DateTimeFormat(undefined,{year:"numeric",month:"short",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false,timeZone:"UTC"}).format(date)} UTC`;
  }
  function formatFlux(value) {
    const number=Number(value);
    return Number.isFinite(number)&&number>=0?number.toExponential(3):"—";
  }
  function setPill(element,state,label){if(!element)return;element.textContent=label;element.className=`status-pill status-${state}`;}
  function showToast(message){const toast=byId("error-toast");toast.textContent=message;toast.hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>{toast.hidden=true},7000);}
  function updateClock(){byId("utc-clock").textContent=`UTC ${new Intl.DateTimeFormat(undefined,{hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false,timeZone:"UTC"}).format(new Date())}`;}

  function updateActivityRisk(current){
    const card=byId("activity-risk-card"),label=byId("sun-risk"),detail=byId("sun-risk-detail"),pill=byId("sun-risk-pill");
    if(!current||current.stale||typeof current.elevated_xray_activity!=="boolean"){
      card.className="card activity-risk-card activity-risk-unknown";
      label.textContent=current&&current.stale?"STATUS UNKNOWN":"UNAVAILABLE";
      detail.textContent=current&&current.stale
        ?"Latest GOES observation is stale; current activity cannot be assessed."
        :"A fresh NOAA GOES observation is unavailable; current activity cannot be assessed.";
      setPill(pill,current&&current.stale?"warning":"offline",current&&current.stale?"STALE":"UNAVAILABLE");
      return;
    }
    if(current.elevated_xray_activity){
      card.className="card activity-risk-card activity-risk-elevated";
      label.textContent="ELEVATED ACTIVITY";
      detail.textContent="GOES X-ray flux is at or above C1.0. This indicates current activity, not a confirmed upcoming flare.";
      setPill(pill,"warning","ELEVATED");
    }else{
      card.className="card activity-risk-card activity-risk-clear";
      label.textContent="ALL CLEAR";
      detail.textContent="Latest fresh GOES X-ray flux is below C1.0. This reflects current conditions, not a guarantee about future activity.";
      setPill(pill,"online","ALL CLEAR");
    }
  }

  function navigate(view) {
    const valid=["sun","earth","historical","forecast","events","health"];
    const target=valid.includes(view)?view:"sun";
    document.querySelectorAll("[data-view-section]").forEach(section=>{const active=section.dataset.viewSection===target;section.hidden=!active;section.classList.toggle("active",active);});
    document.querySelectorAll("[data-view]").forEach(link=>link.classList.toggle("active",link.dataset.view===target));
    const names={sun:["LIVE OBSERVATIONS","VIEW SUN"],earth:["ORBITAL VIEW","VIEW EARTH"],historical:["PERSISTED GOES DATA","HISTORICAL OBSERVATIONS"],forecast:["NOAA SWPC","SOLAR PROBABILITY FORECAST"],events:["NASA DONKI","NASA EVENTS"],health:["CONNECTION STATUS","SYSTEM HEALTH"]};
    byId("view-eyebrow").textContent=names[target][0];byId("view-title").textContent=names[target][1];
    history.replaceState(null,"",`#${target}`);
    byId("sidebar").classList.remove("open");byId("sidebar-backdrop").classList.remove("open");
    if(target==="earth") loadEarthImage();
    if(target==="historical") loadHistory();
    if(target==="forecast") loadForecast();
    if(target==="events") loadEvents();
    if(target==="health") loadHealth();
  }

  async function loadSun() {
    try{
      const [current,live]=await Promise.all([window.SolarApi.current(),window.SolarApi.live()]);
      latestLive=live;
      updateActivityRisk(current);
      const observation=current.observation;
      byId("sun-flux").textContent=formatFlux(observation.flux);
      byId("sun-class").textContent=current.classification.classification||"—";
      byId("sun-satellite").textContent=observation.satellite==null?"Unknown":`GOES-${observation.satellite}`;
      byId("sun-observed").textContent=formatTimestamp(observation.time_tag);
      byId("sun-freshness").textContent=current.stale?"STALE":"LIVE";
      byId("sun-age").textContent=current.stale?`Observation ${Math.round(current.observation_age_seconds/60)} min old`:"Fresh observed measurement";
      byId("sidebar-status-dot").className=`status-dot ${current.stale?"":"online"}`;
      byId("sidebar-status-label").textContent=current.stale?"STALE":"CONNECTED";
      byId("sidebar-status-time").textContent=`Observed ${formatTimestamp(observation.time_tag)}`;
      const observations=(Array.isArray(live.xray&&live.xray.history)?live.xray.history:[]);
      window.SolarCharts.ensureClassCharts(observations,selectedRange);
    }catch(error){
      updateActivityRisk(null);
      byId("sun-flux").textContent="—";byId("sun-class").textContent="—";byId("sun-satellite").textContent="—";
      byId("sun-freshness").textContent="UNAVAILABLE";byId("sun-age").textContent=error.message||"NOAA GOES unavailable";
      byId("sidebar-status-dot").className="status-dot";byId("sidebar-status-label").textContent="OFFLINE";byId("sidebar-status-time").textContent="NOAA GOES unavailable";
      window.SolarCharts.ensureClassCharts([],selectedRange);
      showToast(error.message||"NOAA GOES data unavailable.");
    }
  }

  function classifyFluxForTable(value){
    return window.SolarCharts.classifyClass(value);
  }

  async function loadHistory(){
    const body=byId("history-body");body.innerHTML='<tr><td class="table-message" colspan="4">Loading historical observations…</td></tr>';
    try{
      const payload=await window.SolarApi.history(500);
      if(!payload||!Array.isArray(payload.observations)){
        console.error("[SolarDashboard] Invalid response from /api/solar/history",payload);
        throw new Error("Invalid response from /api/solar/history: expected an observations array.");
      }
      const observations=payload.observations.slice().sort((a,b)=>new Date(a.time_tag||a.observed_at)-new Date(b.time_tag||b.observed_at));
      latestHistory=observations;
      const filtered=selectedClass==="ALL"?observations:observations.filter(item=>classifyFluxForTable(item.flux)===selectedClass);
      const fluxes=filtered.map(item=>Number(item.flux)).filter(Number.isFinite);
      byId("history-count").textContent=String(filtered.length);
      byId("history-max").textContent=fluxes.length?formatFlux(Math.max(...fluxes)):"—";
      byId("history-min").textContent=fluxes.length?formatFlux(Math.min(...fluxes)):"—";
      byId("history-average").textContent=fluxes.length?formatFlux(fluxes.reduce((a,b)=>a+b,0)/fluxes.length):"—";
      byId("history-source").textContent=`Source: ${payload.source||"Supabase PostgreSQL"} · Chronological UTC`;
      window.SolarCharts.renderHistory(filtered);
      body.replaceChildren();
      if(filtered.length===0){body.innerHTML='<tr><td class="table-message" colspan="4">No observations exist for this range and class filter.</td></tr>';}
      else for(const item of filtered.slice(-100).reverse()){
        const row=document.createElement("tr");
        row.innerHTML=`<td>${formatTimestamp(item.time_tag||item.observed_at)}</td><td><span class="flare-badge">${classifyFluxForTable(item.flux)}</span></td><td>${formatFlux(item.flux)}</td><td>${item.satellite==null?"—":`GOES-${item.satellite}`}</td>`;
        body.append(row);
      }
      try{
        const nasa=await window.SolarApi.nasaEvents();
        const eventContainer=byId("historical-nasa-events");
        eventContainer.replaceChildren();
        const flareEvents=(nasa.events||[]).slice(0,20);
        if(flareEvents.length===0){eventContainer.innerHTML='<div class="empty-state">No NASA DONKI flare records were returned for this catalog window.</div>';}
        else flareEvents.forEach(event=>addEventRow(eventContainer,event,"flare"));
      }catch(error){
        byId("historical-nasa-events").innerHTML='<div class="empty-state">NASA DONKI historical flare events could not be retrieved.</div>';
      }
    }catch(error){
      latestHistory=[];body.innerHTML='<tr><td class="table-message" colspan="4">Historical observations could not be retrieved.</td></tr>';
      byId("history-count").textContent="—";byId("history-max").textContent="—";byId("history-min").textContent="—";byId("history-average").textContent="—";
      window.SolarCharts.renderHistory([]);
      showToast(error.message||"Historical observations unavailable.");
    }
  }

  function addEventRow(container,event,type) {
    const row=document.createElement("div");row.className="event-item";
    const details=document.createElement("span");details.className="event-details";
    if(type==="cme"){
      const speed=Number.isFinite(Number(event.speed_km_s))?`${Number(event.speed_km_s).toFixed(0)} km/s`:"Speed unavailable";
      details.textContent=`${event.event_id||"CME"} · ${speed}`;
    }else details.textContent=`${event.flare_class||"Flare class unavailable"} · ${event.event_id||"NASA event"}`;
    const time=document.createElement("span");time.className="event-time";time.textContent=formatTimestamp(event.peak_time||event.start_time||event.begin_time);
    row.append(details,time);container.append(row);
  }

  async function loadEvents(){
    const flareContainer=byId("nasa-flare-events"),cmeContainer=byId("nasa-cme-events");
    flareContainer.innerHTML='<div class="empty-state">Loading flare events…</div>';cmeContainer.innerHTML='<div class="empty-state">Loading CME events…</div>';
    const [flares,cmes]=await Promise.allSettled([window.SolarApi.nasaEvents(),window.SolarApi.nasaCmeEvents()]);
    if(flares.status==="fulfilled"){
      const events=flares.value.events||[];setPill(byId("flare-events-status"),"online","AVAILABLE");flareContainer.replaceChildren();
      if(events.length===0) flareContainer.innerHTML='<div class="empty-state">No NASA DONKI flare records were returned. This does not establish that no flare occurred.</div>';
      else events.slice(0,30).forEach(event=>addEventRow(flareContainer,event,"flare"));
    }else{setPill(byId("flare-events-status"),"offline","UNAVAILABLE");flareContainer.innerHTML='<div class="empty-state">NASA DONKI flare events could not be retrieved.</div>';}
    if(cmes.status==="fulfilled"){
      const events=cmes.value.events||[];setPill(byId("cme-events-status"),"online","AVAILABLE");cmeContainer.replaceChildren();
      if(events.length===0) cmeContainer.innerHTML='<div class="empty-state">No NASA DONKI CME records were returned. This does not establish that no CME occurred.</div>';
      else events.slice(0,30).forEach(event=>addEventRow(cmeContainer,event,"cme"));
    }else{setPill(byId("cme-events-status"),"offline","UNAVAILABLE");cmeContainer.innerHTML='<div class="empty-state">NASA DONKI CME events could not be retrieved.</div>';}
  }

  async function loadForecast(){
    byId("forecast-grid").innerHTML='<div class="empty-state">Loading NOAA probabilities…</div>';setPill(byId("forecast-status"),"unknown","CHECKING");
    try{
      const payload=await window.SolarApi.probabilities();const forecasts=payload.forecasts||[];latestForecast=payload;
      if(!forecasts.length) throw new Error("NOAA returned no published probability records.");
      const latest=forecasts.slice().sort((a,b)=>new Date(b.date||0)-new Date(a.date||0))[0];
      const classes=[["C","c_class"],["M","m_class"],["X","x_class"]];
      byId("forecast-grid").replaceChildren();
      classes.forEach(([name,prefix])=>{
        const card=document.createElement("article");card.className="card forecast-class";
        const values=[1,2,3].map(day=>latest[`${prefix}_${day}_day`]).filter(value=>value!==undefined&&value!==null&&Number.isFinite(Number(value)));
        card.innerHTML=`<span class="card-label">${name}-CLASS FLARE</span><strong>${values.length?`${Number(values[0]).toFixed(0)}%`:"—"}</strong><span>1-day official NOAA probability</span>`;
        const periods=document.createElement("div");periods.className="forecast-periods";
        [1,2,3].forEach(day=>{
          const value=latest[`${prefix}_${day}_day`];const row=document.createElement("div");row.className="forecast-period";
          row.innerHTML=`<span>${day}-day period</span><b>${value!==undefined&&value!==null?`${value}%`:"Unavailable"}</b>`;periods.append(row);
        });
        card.append(periods);byId("forecast-grid").append(card);
      });
      setPill(byId("forecast-status"),"online","OFFICIAL NOAA");
      byId("forecast-meta").innerHTML=`<span>Issue date: ${formatTimestamp(latest.date)}</span><span>Last successful retrieval: ${formatTimestamp(payload.retrieved_at||new Date())}</span>`;
      byId("forecast-source").textContent="Source: NOAA SWPC solar_probabilities.json — official published probability values";
    }catch(error){
      setPill(byId("forecast-status"),"offline","UNAVAILABLE");byId("forecast-grid").innerHTML='<div class="empty-state">Official NOAA forecast unavailable. No forecast percentages are displayed.</div>';
      byId("forecast-meta").textContent="";byId("forecast-source").textContent="Source: NOAA SWPC — retrieval failed";
    }
  }

  async function loadHealth(){
    const log=byId("health-log");log.innerHTML='<div class="empty-state">Checking backend integrations…</div>';
    const rows=[];const now=new Date();
    try{const live=await window.SolarApi.live();const available=live&&live.xray&&live.xray.status==="available";setPill(byId("health-noaa-goes"),available?"online":"warning",available?"CONNECTED":"STALE");byId("health-goes-detail").textContent=available?`Latest GOES reading ${formatTimestamp(live.xray.observation.time_tag)}`:"GOES live reading unavailable";rows.push(["NOAA GOES",available?"Successful retrieval":"No valid live reading",formatTimestamp(now)]);}catch(error){setPill(byId("health-noaa-goes"),"offline","UNAVAILABLE");byId("health-goes-detail").textContent=error.message;rows.push(["NOAA GOES","Retrieval failed",formatTimestamp(now)])}
    try{const forecast=await window.SolarApi.probabilities();const available=Array.isArray(forecast.forecasts)&&forecast.forecasts.length>0;setPill(byId("health-noaa-forecast"),available?"online":"offline",available?"CONNECTED":"UNAVAILABLE");byId("health-forecast-detail").textContent=available?`Retrieved ${forecast.forecasts.length} official records`:"No probability records";rows.push(["NOAA probabilities",available?"Successful retrieval":"No records",formatTimestamp(now)])}catch(error){setPill(byId("health-noaa-forecast"),"offline","UNAVAILABLE");byId("health-forecast-detail").textContent=error.message;rows.push(["NOAA probabilities","Retrieval failed",formatTimestamp(now)])}
    try{const status=await window.SolarApi.nasaStatus();latestNasaStatus=status;const available=status.status==="available";setPill(byId("health-nasa"),available?"online":status.status==="unavailable"?"offline":"warning",available?"AVAILABLE":String(status.status||"UNKNOWN").toUpperCase());byId("health-nasa-detail").textContent=status.message||"NASA DONKI status received";rows.push(["NASA DONKI",status.message||status.status,formatTimestamp(status.last_checked_at||now)])}catch(error){setPill(byId("health-nasa"),"offline","UNAVAILABLE");byId("health-nasa-detail").textContent=error.message;rows.push(["NASA DONKI","Retrieval failed",formatTimestamp(now)])}
    try{latestDatabase=await window.SolarApi.databaseStatus();setPill(byId("health-database"),latestDatabase.connected?"online":"offline",latestDatabase.connected?"CONNECTED":"OFFLINE");byId("health-database-detail").textContent=latestDatabase.connected?"Supabase PostgreSQL connected":"Database unavailable";rows.push(["Supabase PostgreSQL",latestDatabase.connected?"Connected":"Unavailable",formatTimestamp(now)])}catch(error){setPill(byId("health-database"),"offline","UNAVAILABLE");byId("health-database-detail").textContent=error.message;rows.push(["Supabase PostgreSQL","Retrieval failed",formatTimestamp(now)])}
    log.replaceChildren();rows.forEach(([name,result,time])=>{const row=document.createElement("div");row.className="health-row";row.innerHTML=`<strong>${name}</strong><span>${result}</span><span>${time}</span>`;log.append(row);});
  }

  async function refreshNow(){
    const button=byId("refresh-button");button.disabled=true;
    try{
      await window.SolarApi.refresh();
      await loadSun();
      const active=document.querySelector("[data-view-section]:not([hidden])")?.dataset.viewSection;
      if(active==="historical") await loadHistory();
      if(active==="forecast") await loadForecast();
      if(active==="events") await loadEvents();
      if(active==="health") await loadHealth();
    }catch(error){showToast(error.message||"Refresh failed.");}
    finally{button.disabled=false;}
  }

  async function loadEarthImage(){
    const image=byId("earth-observation-image");
    const status=byId("earth-image-status");
    status.textContent="Source: NASA DSCOVR EPIC · Loading latest published observation";
    try{
      const payload=await window.SolarApi.earthImage();
      image.src=`${payload.image_url}?cb=${Date.now()}`;
      status.textContent=`Source: ${payload.source} · Captured ${formatTimestamp(payload.captured_at)} · ${payload.caption}`;
    }catch(error){
      image.removeAttribute("src");
      status.textContent=`Source: NASA DSCOVR EPIC · Image unavailable: ${error.message||"retrieval failed"}`;
    }
  }

  function setupSunImage(){
    const image=byId("sun-observation-image");
    const status=byId("sun-image-status");
    image.addEventListener("load",()=>{status.textContent="Source: NOAA GOES SUVI 195 Å · Latest published image";});
    image.addEventListener("error",()=>{status.textContent="Source: NOAA GOES SUVI · Latest image unavailable; numerical GOES measurements remain active.";});
  }

  function setupRadarFallback(){
    const iframe=byId("orbital-radar"),fallback=byId("radar-fallback");
    let loaded=false;
    iframe.addEventListener("load",()=>{loaded=true;fallback.hidden=true;});
    iframe.addEventListener("error",()=>{fallback.hidden=false;});
    setTimeout(()=>{if(!loaded) fallback.hidden=false},10000);
  }

  function start(){
    updateClock();setInterval(updateClock,1000);
    document.querySelectorAll("[data-view]").forEach(button=>button.addEventListener("click",()=>navigate(button.dataset.view)));
    document.querySelectorAll("[data-range]").forEach(button=>button.addEventListener("click",()=>{selectedRange=Number(button.dataset.range);document.querySelectorAll("[data-range]").forEach(item=>item.classList.toggle("active",item===button));window.SolarCharts.ensureClassCharts(latestLive&&latestLive.xray&&latestLive.xray.history?latestLive.xray.history:[],selectedRange);}));
    document.querySelectorAll("[data-class]").forEach(button=>button.addEventListener("click",()=>{selectedClass=button.dataset.class;document.querySelectorAll("[data-class]").forEach(item=>item.classList.toggle("active",item===button));loadHistory();}));
    byId("refresh-button").addEventListener("click",refreshNow);
    byId("mobile-menu").addEventListener("click",()=>{byId("sidebar").classList.add("open");byId("sidebar-backdrop").classList.add("open");});
    byId("mobile-close").addEventListener("click",()=>{byId("sidebar").classList.remove("open");byId("sidebar-backdrop").classList.remove("open");});
    byId("sidebar-backdrop").addEventListener("click",()=>{byId("sidebar").classList.remove("open");byId("sidebar-backdrop").classList.remove("open");});
    setupSunImage();
    setupRadarFallback();
    const initial=(location.hash||"#sun").slice(1);navigate(initial);
    loadSun();
    refreshTimer=setInterval(()=>{loadSun();const active=document.querySelector("[data-view-section]:not([hidden])")?.dataset.viewSection;if(active==="forecast")loadForecast();if(active==="health")loadHealth();},REFRESH_INTERVAL_MS);
  }

  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",start,{once:true});else start();
})();
