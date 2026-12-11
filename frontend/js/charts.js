(function () {
  "use strict";

  const MAX_CONTIGUOUS_GAP_MS = 10 * 60 * 1000;
  const classCharts = new Map();
  let historyChart = null;

  function parseTime(value) {
    if (typeof value !== "string" || !value.trim()) return null;
    const text = value.trim();
    const utcText = /(?:Z|[+-]\d{2}(?::?\d{2})?)$/i.test(text) ? text : `${text}Z`;
    const time = Date.parse(utcText);
    return Number.isFinite(time) ? time : null;
  }

  function formatTick(value) {
    const time = Number(value);
    if (!Number.isFinite(time)) return "";
    return new Intl.DateTimeFormat(undefined, {
      month:"short", day:"2-digit", hour:"2-digit", minute:"2-digit",
      hour12:false, timeZone:"UTC", hourCycle:"h23"
    }).format(new Date(time));
  }

  function classifyClass(flux) {
    const value = Number(flux);
    if (!Number.isFinite(value) || value < 1e-8) return "Below A";
    if (value >= 1e-4) return "X";
    if (value >= 1e-5) return "M";
    if (value >= 1e-6) return "C";
    if (value >= 1e-7) return "B";
    return "A";
  }

  function breakGaps(points) {
    const plotted = [];
    points.forEach((point, index) => {
      if (index > 0 && point.x - points[index - 1].x > MAX_CONTIGUOUS_GAP_MS) {
        plotted.push({ x:(points[index - 1].x + point.x) / 2, y:null });
      }
      plotted.push(point);
    });
    return plotted;
  }

  function chartOptions(unit, color) {
    return {
      responsive:true, maintainAspectRatio:false, animation:false,
      interaction:{intersect:false,mode:"index"},
      plugins:{
        legend:{display:false},
        tooltip:{callbacks:{
          title(items){ return items.length ? `${formatTick(items[0].parsed.x)} UTC` : ""; },
          label(item){ return `Flux: ${Number(item.parsed.y).toExponential(3)} ${unit}`; }
        }}
      },
      scales:{
        x:{type:"linear",grid:{color:"rgba(145,169,206,.07)"},border:{display:false},ticks:{color:"#75839b",maxTicksLimit:5,callback:formatTick,font:{family:"DM Mono",size:8}}},
        y:{type:"logarithmic",grid:{color:"rgba(145,169,206,.08)"},border:{display:false},ticks:{color:"#75839b",callback:value=>Number(value)>0?Number(value).toExponential(0):"",font:{family:"DM Mono",size:8}},title:{display:true,text:`W/m² · ${color}`,color:"#75839b",font:{family:"DM Mono",size:8}}}
      }
    };
  }

  function ensureClassCharts(observations, hours) {
    const grid = document.getElementById("class-chart-grid");
    if (!grid) return;
    const classes = [
      ["B",1e-7,1e-6,"#66d9e8"],
      ["C",1e-6,1e-5,"#ffd166"],
      ["M",1e-5,1e-4,"#ff9a42"],
      ["X",1e-4,Infinity,"#ff727d"],
    ];
    const cutoff = hours ? Date.now() - hours * 60 * 60 * 1000 : null;
    grid.replaceChildren();

    classes.forEach(([name,low,high,color]) => {
      const host = document.createElement("article");
      host.className = "card class-chart";
      host.innerHTML = `<div class="class-chart-header"><strong>${name}-CLASS</strong><span>${low.toExponential(0)} ${high === Infinity ? "and above" : `to &lt; ${high.toExponential(0)}`} W/m²</span></div><div class="mini-chart-wrap"><canvas id="class-chart-${name}" aria-label="${name}-class GOES X-ray observations" role="img"></canvas><div class="chart-empty" id="class-empty-${name}"><span>Loading observations…</span></div></div>`;
      grid.append(host);

      const points = (Array.isArray(observations) ? observations : [])
        .map(item => ({x:parseTime(item.time_tag || item.observed_at),y:Number(item.flux)}))
        .filter(point => {
          if (point.x === null || !Number.isFinite(point.y) || point.y < low || (high !== Infinity && point.y >= high)) return false;
          return cutoff === null || point.x >= cutoff;
        })
        .sort((a,b)=>a.x-b.x);
      const empty = document.getElementById(`class-empty-${name}`);
      const canvas = document.getElementById(`class-chart-${name}`);

      if (points.length === 0) {
        empty.hidden = false;
        empty.querySelector("span").textContent = `No real ${name}-class observations in this range`;
        if (classCharts.has(name)) { classCharts.get(name).destroy(); classCharts.delete(name); }
        return;
      }
      empty.hidden = true;
      if (typeof window.Chart !== "function") { empty.hidden=false; empty.querySelector("span").textContent="Chart library unavailable"; return; }
      if (classCharts.has(name)) classCharts.get(name).destroy();
      const chart = new window.Chart(canvas,{
        type:"line",
        data:{datasets:[{label:`${name}-class GOES flux`,data:breakGaps(points),parsing:false,borderColor:color,backgroundColor:"rgba(101,174,245,.06)",borderWidth:2,pointRadius:points.length>100?0:2,fill:true,tension:.14,spanGaps:false}]},
        options:chartOptions("W/m²",name)
      });
      classCharts.set(name,chart);
    });
  }

  function renderHistory(observations) {
    const canvas = document.getElementById("history-chart");
    const empty = document.getElementById("history-chart-empty");
    if (!canvas) return;
    const points=(Array.isArray(observations)?observations:[])
      .map(item=>({x:parseTime(item.time_tag||item.observed_at),y:Number(item.flux)}))
      .filter(point=>point.x!==null&&Number.isFinite(point.y)&&point.y>0)
      .sort((a,b)=>a.x-b.x);
    if (points.length===0) {
      if(historyChart){historyChart.destroy();historyChart=null;}
      empty.hidden=false;empty.querySelector("p").textContent="No observations exist for this range";
      return;
    }
    if(typeof window.Chart!=="function"){empty.hidden=false;empty.querySelector("p").textContent="Chart library unavailable";return;}
    empty.hidden=true;
    if(historyChart) historyChart.destroy();
    historyChart=new window.Chart(canvas,{
      type:"line",
      data:{datasets:[{label:"GOES X-ray flux",data:breakGaps(points),parsing:false,borderColor:"#ff9a42",backgroundColor:"rgba(255,154,66,.08)",borderWidth:2,pointRadius:points.length>200?0:2,fill:true,tension:.12,spanGaps:false}]},
      options:chartOptions("W/m²","GOES")
    });
  }

  window.SolarCharts=Object.freeze({ensureClassCharts,renderHistory,classifyClass});
})();
