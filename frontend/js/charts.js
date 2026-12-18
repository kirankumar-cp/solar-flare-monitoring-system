(function () {
  "use strict";

  const MAX_CONTIGUOUS_GAP_MS = 10 * 60 * 1000;
  let liveXrayChart = null;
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

  function renderXrayChart(observations, hours) {
    const canvas = document.getElementById("live-xray-chart");
    const empty = document.getElementById("live-xray-chart-empty");
    if (!canvas) return;
    const cutoff = hours ? Date.now() - hours * 60 * 60 * 1000 : null;
    const points = (Array.isArray(observations) ? observations : [])
      .map(item => ({x:parseTime(item.time_tag || item.observed_at),y:Number(item.flux)}))
      .filter(point => point.x !== null && Number.isFinite(point.y) && point.y > 0 && (cutoff === null || point.x >= cutoff))
      .sort((a,b)=>a.x-b.x);

    if (points.length === 0) {
      if (liveXrayChart) { liveXrayChart.destroy(); liveXrayChart = null; }
      empty.hidden = false;
      empty.querySelector("p").textContent = "No GOES observations exist for this range";
      return;
    }
    if (typeof window.Chart !== "function") {
      empty.hidden = false;
      empty.querySelector("p").textContent = "Chart library unavailable";
      return;
    }
    empty.hidden = true;
    if (liveXrayChart) liveXrayChart.destroy();
    liveXrayChart = new window.Chart(canvas,{
      type:"line",
      data:{datasets:[{label:"GOES X-ray flux",data:breakGaps(points),parsing:false,borderColor:"#ff9a42",backgroundColor:"rgba(255,154,66,.08)",borderWidth:2,pointRadius:points.length>200?0:2,fill:true,tension:.12,spanGaps:false}]},
      options:chartOptions("W/m²","GOES")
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

  window.SolarCharts=Object.freeze({renderXrayChart,renderHistory,classifyClass});
})();
