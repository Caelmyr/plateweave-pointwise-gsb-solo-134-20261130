"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const svgNS = "http://www.w3.org/2000/svg";
const roles = {reference:"Reference",cyan:"Blue film",magenta:"Berry film",yellow:"Gold film",proof:"Actual proof"};
const enumerated = {
  polarity:["dark","light"], fit_model:["translation","similarity","affine"],
  support_mode:["common","reference","any"], ink_render:["continuous","solid"], plate_polarity:["dark","light"],
  plate_output:["binary","gray"], island_sort:["area","position"], strip_direction:["horizontal","vertical"],
  edge_direction:["rising","falling"], sheet_orientation:["fit","portrait","landscape"],
  paired_crop_support:["common","both originals"], paired_crop_layout:["horizontal","vertical"],
  extract_side:["right","left"], press_margin_side:["inside","outside"], set_film_tone:["positive","negative"],
  rule_edge_direction:["falling","rising"],station_tones:["all","paper","ink"],
};
const boolean = new Set(["mark_overlap_parts","include_open_background","set_common_only"]);
const arrays = new Set(["color_compare_rgb","sheet_margins","physical_limits","fiducial_points","grid_points","stock_edges"]);
const defaults = {
  arm_radius:7, mark_half_width:1, mark_strength:.28, max_marks:24, fit_gate:1.5, station_side:24, search_radius:3,
  patch_correlation:.55, placement_uncertainty:.5, plate_threshold:.45, overlap_layers:2, overlap_piece:18,
  paper_white:.96, connectivity:1, island_area:8, opening_area:10, stroke_reach:17, stroke_stations:18, stroke_minimum:4,
  film_min_width:3.2, paper_cells:4, density_rows:5, density_columns:7, dense_gate:.22, grid_support:.60,
  profile_half_width:3, border_px:15, tone_steps:7, strip_white:.95, strip_margin:2, edge_half_width:11, edge_stations:19,
  edge_warning:3, dot_blur:1.35, dot_exclusion:4, dot_luma_contrast:.17, screen_period_min:3, screen_period_max:25,
  sheet_width:297, sheet_height:210, sheet_copies:4, gutter_x:4, gutter_y:4, sheet_margins:[8,8,8,8],
  physical_limits:[0,0,180,110], color_compare_rgb:[247,246,229],
};
const state = {
  tools:[], tool:"overlay", group:"Film", doc:null, role:"reference", mode:"probe", config:{}, opts:{},
  fragment:null, pendingPair:null, measure:null, saved:null, picked:new Set(), preview:null, attach:null, busy:false,
};
const paint = {cyan:"#24b892",magenta:"#dc438a",blue:"#4662ca",gray:"#757f84"};

function node(tag,text,cls) {
  const result = document.createElement(tag);
  if (text !== undefined && text !== null) result.textContent = text;
  if (cls) result.className = cls;
  return result;
}
function svg(tag,attributes = {}) {
  const result = document.createElementNS(svgNS,tag);
  for (const [key,value] of Object.entries(attributes)) result.setAttribute(key,value);
  return result;
}
function tool() {return state.tools.find((spec)=>spec.key===state.tool);}
function path(part="") {
  if (!state.doc) throw new Error("Open a press job first.");
  return "/api/jobs/"+state.doc.job.key+part;
}
function status(text="", error=false, dialog=false) {
  const out = $(dialog ? "#dialog-notice" : "#notice");
  out.textContent=text;
  out.classList.toggle("error",error);
}
async function request(url,verb="GET",data,format="json") {
  const init={method:verb};
  if(data instanceof FormData) init.body=data;
  else if(data!==undefined) {init.headers={"Content-Type":"application/json"};init.body=JSON.stringify(data);}
  const response=await fetch(url, init);
  if(!response.ok) {
    const payload=await response.json().catch(()=>({}));
    throw new Error(payload.error||`PlateWeave could not complete this operation (HTTP ${response.status}).`);
  }
  return format==="blob" ? response.blob() : response.json();
}
async function task(action, working, dialog=false) {
  if(state.busy) return;
  state.busy=true;
  status(working,false,dialog);
  controlsBusy();
  try {await action();}
  catch(e){status(e.message||String(e),true,dialog);}
  finally{state.busy=false;controlsBusy();}
}
function controlsBusy(){
  const locked = !state.doc || state.busy;
  for (const selector of ["#measure","#preset","#show-result","#show-original","#save-reading","#bundle","#compare","#job-settings","#verify-run"]) {
    const e=$(selector);
    e.disabled=locked||selector==="#save-reading"&&(!state.measure||state.measure.tool==="saved-compare")||selector==="#preset"&&!state.doc?.job.settings.sample_presets?.[state.tool];
  }
}
function selectTool(key) {
  const spec=state.tools.find((item)=>item.key===key);
  if(!spec) return;
  state.tool=key;
  state.group=spec.group;
  state.measure=null;
  state.saved=null;
  state.opts={};
  $("#advanced-options").value="";
  $("#tool-title").textContent=spec.name;
  $("#tool-summary").textContent=spec.summary;
  $("#reading-title").value="";
  $("#results-title").textContent="Measurements";
  $("#source-summary").textContent="";
  for (const id of ["#metrics","#traces","#result-data","#result-notes","#adopt-buttons"]) $(id).replaceChildren();
  $("#verify-panel").hidden=true;
  status();
  if(state.doc && !["source_role","moving_role"].some((k)=>spec.fields.includes(k))) state.role="reference";
  renderTools();
  renderOptions();
  renderSources();
  viewOriginal();
  controlsBusy();
}
function renderTools(){
  const groups=$("#groups");
  groups.replaceChildren();
  const families=[...new Set(state.tools.map((t)=>t.group))];
  for(const family of families){
    const b=node("button",family,family===state.group?"active":"");
    b.type="button";
    b.addEventListener("click",()=>{state.group=family;$("#tool-search").value="";renderTools();});
    groups.append(b);
  }
  const query=$("#tool-search").value.trim().toLowerCase();
  const items=state.tools.filter((spec)=>query ? (spec.name+" "+spec.summary).toLowerCase().includes(query) : spec.group===state.group);
  $("#tool-items").replaceChildren();
  for(const spec of items){
    const b=node("button",spec.name,spec.key===state.tool?"active":"");
    b.type="button";b.dataset.tool=spec.key;
    b.addEventListener("click",()=>selectTool(spec.key));
    $("#tool-items").append(b);
  }
}
function enumFor(key){
  if (key==="source_role") return Object.keys(state.doc?.assets||{reference:{}});
  if (key==="set_preview_role") return Object.keys(state.doc?.assets||{reference:{}}).filter((k)=>k!=="proof");
  if (key==="moving_role") return Object.keys(state.doc?.assets||{}).filter((r)=>r!=="reference");
  return enumerated[key];
}
function renderOptions(){
  const panel=$("#settings");panel.replaceChildren();
  for(const key of tool()?.fields||[]){
    if (key==="ruler"||key==="pairs") {
      const button=node("button",key==="ruler"?"Mark ruler":"Add paired marks","aux");
      button.type="button";button.addEventListener("click",()=>pickMode(key==="ruler"?"scale":"pairs"));
      panel.append(button);
      if(key==="ruler"){
        const label=node("label");const input=node("input");input.type="number";input.min=".01";input.step="any";
        input.value=state.config.scale?.length_mm??"";
        input.id="ruler-mm";
        label.append(node("span","Known ruler, mm"),input);
        input.addEventListener("change",()=>{if(state.config.scale && Number(input.value)>0)state.config.scale.length_mm=+input.value;});
        panel.append(label);
      }
      continue;
    }
    const label=node("label");
    const title=key.replaceAll("_"," ").replace(/^./,(s)=>s.toUpperCase());
    label.append(node("span",title));
    const list=enumFor(key);
    let input;
    if(list){
      input=node("select");
      if(!list.length) input.append(node("option","Attach an original"));
      for(const name of list){
        const opt=node("option",roles[name]||name);
        opt.value=name;input.append(opt);
      }
      if (key==="source_role"||key==="moving_role") label.classList.add("full");
      input.value=String(state.opts[key]??list[0]??"");
    }else if(boolean.has(key)){
      input=node("input");input.type="checkbox";input.checked=state.opts[key]??(["mark_overlap_parts","set_common_only"].includes(key));label.classList.add("boolean");
    }else if(arrays.has(key)){
      input=node("input");input.type="text";input.placeholder=JSON.stringify(defaults[key]??[]);
      if(state.opts[key]!==undefined) input.value=JSON.stringify(state.opts[key]);
      label.classList.add("full");
    }else{
      input=node("input");input.type="number";input.step="any";input.placeholder=defaults[key]??"Default";
      if(state.opts[key]!==undefined) input.value=state.opts[key];
    }
    input.dataset.option=key;
    input.addEventListener("change",()=>{
      if (key==="source_role"&&state.doc?.assets[input.value]) {
        state.role=input.value;renderSources();viewOriginal();
      }
    });
    label.append(input);panel.append(label);
  }
}
function mergeControls(){
  const options={...state.opts};
  for(const element of $$("#settings [data-option]")){
    const key=element.dataset.option;
    if(element.type==="checkbox") options[key]=element.checked;
    else if(element.value){
      options[key]=arrays.has(key) ? JSON.parse(element.value) : element.type==="number" ? Number(element.value) : element.value;
    }
  }
  if ($("#advanced-options").value.trim()) {
    const typed=JSON.parse($("#advanced-options").value);
    if(!typed||typeof typed!=="object"||Array.isArray(typed)) throw new Error("Advanced options must be a JSON object.");
    Object.assign(options,typed);
  }
  state.opts=options;
  return {...state.config,options};
}
function currentConfig(){
  return {...state.config,options:{...state.opts}};
}
function loadDocument(doc,reuse=false) {
  state.doc=doc;
  state.picked.clear();
  const j=doc.job;
  if(!reuse) {
    state.config={};
    for(const name of ["box","line_start","line_end","scale","pairs","moving_box"]) {
      if(j.settings[name]!==undefined) state.config[name]=structuredClone(j.settings[name]);
    }
    state.role="reference";
    state.pendingPair=null;
    history.replaceState(null,"","#"+j.key);
    selectTool("overlay");
  }
  $("#job-name").textContent=j.title;
  const n=Object.keys(doc.assets).length;
  $("#job-source").textContent=[n+" original"+(n===1?"":"s"),Object.values(doc.assets).some((asset)=>asset.synthetic)?"Synthetic practice materials":"Imported sources"].join(" · ");
  renderSources();renderReadings();viewOriginal();controlsBusy();
}
function renderSources(){
  const sources=$("#sources"); sources.replaceChildren();
  if(!state.doc) return;
  for(const [key,label] of Object.entries(roles)){
    const a=state.doc.assets[key];
    const group=node("div",null,"source-unit");
    const b=node("button",null,"source-btn"+(state.role===key?" active":"")+(!a?" removed":""));
    const swatch=node("span",null,"source-dye "+key);
    b.append(swatch,document.createTextNode(label));b.type="button";
    b.addEventListener("click",()=>{
      if(!a){uploadRole(key);return;}
      state.role=key;
      const field=$("[data-option=source_role]");
      if(field&&[...field.options].some((v)=>v.value===key)) field.value=key;
      renderSources();viewOriginal();
    });
    const more=node("button",a?"↥":"+");
    more.title=a?`Replace ${label.toLowerCase()}`:`Attach ${label.toLowerCase()}`;
    more.setAttribute("aria-label",more.title);
    more.addEventListener("click",()=>uploadRole(key));
    group.append(b,more);sources.append(group);
  }
}
function viewOriginal(){
  const a=state.doc?.assets[state.role];
  const wrap=$("#image-wrap");
  $("#empty-stage").hidden=Boolean(state.doc);
  $("#preview-image").hidden=true;
  $("#show-original").classList.add("active");$("#show-result").classList.remove("active");
  wrap.hidden=!a;
  if(!a)return;
  const img=$("#art-image");
  if(img.getAttribute("src")!==a.preview) img.src=a.preview;
  img.alt=`${roles[state.role]} original`;
  $("#image-guide").setAttribute("viewBox",`0 0 ${a.width} ${a.height}`);
  drawGuides();
  const meta=a.width+" × "+a.height+" px · "+roles[state.role];
  $("#selection-status").textContent=meta;
  $("#pixel-values").textContent="";
}
function shapePoints(pts){
  return pts.map((p)=>p.join(",")).join(" ");
}
function overlayPolygon(pts,stroke,closed=false,weight=2){
  return svg(closed?"polygon":"polyline",{points:shapePoints(pts),fill:"none",stroke,"stroke-width":weight,"vector-effect":"non-scaling-stroke"});
}
function pin(out,xy,color,text="",r=3){
  out.append(svg("circle",{cx:xy[0],cy:xy[1],r,stroke:color,"stroke-width":1.6,fill:"none"}));
  if(text){
    const labelNode=svg("text",{x:xy[0]+5,y:xy[1]-4,fill:color,"font-size":"10","font-weight":"bold",stroke:"#f9efdc","stroke-width":1,"paint-order":"stroke"});
    labelNode.textContent=text;out.append(labelNode);
  }
}
function drawGuides(){
  const out=$("#image-guide");out.replaceChildren();
  if(!state.doc)return;
  const key=state.role;
  const config=state.config;
  const b=key==="reference"?config.box:config.moving_box;
  if(b)out.append(svg("rect",{x:b.x,y:b.y,width:b.width,height:b.height,fill:"none",stroke:"#00866d","stroke-dasharray":"5 4","stroke-width":1.3,"vector-effect":"non-scaling-stroke"}));
  if(key==="reference"){
    if(config.line_start&&config.line_end)out.append(overlayPolygon([config.line_start,config.line_end],"#3258c9"));
    if(config.scale)out.append(overlayPolygon([config.scale.origin,config.scale.end],"#0a9c84"));
  }
  if(state.mode==="pairs") {
    for(const p of config.pairs||[])pin(out,key==="reference"?p.base:p.moving,paint.magenta,p.label,5);
    if(state.pendingPair&&key==="reference")pin(out,state.pendingPair,paint.blue,"Pair");
  }
  const result=state.measure;
  if(!result)return;
  const resultRole=result.value.source_role||"reference";
  if(resultRole!==key)return;
  for(const mark of result.marks||[]){
    const color=paint[mark.color]||paint.cyan;
    if(mark.kind==="dot")pin(out,mark.xy,color,mark.text,mark.radius||4);
    else if(mark.kind==="path"&&mark.xy?.length>1)out.append(overlayPolygon(mark.xy,color,mark.closed));
  }
}
function pickMode(mode){
  state.mode=mode;state.fragment=null;state.pendingPair=null;
  for(const t of $$("[data-mode]"))t.classList.toggle("active",t.dataset.mode===mode);
  viewOriginal();
  const guide={probe:"Click to read original pixels.",box:"Click opposite corners of the work frame.",line:"Click start and end on the reference original.",
               scale:"Click both ends of the known ruler on the reference original.",pairs:"Click a reference mark, then its matching mark on the other source."};
  status(guide[mode]);
  if((mode==="scale"||mode==="line"||mode==="pairs")&&state.doc?.assets.reference) {
    state.role="reference";renderSources();viewOriginal();
  }
}
function imageCoordinate(event) {
  const r=$("#image-guide").getBoundingClientRect();
  const a=state.doc.assets[state.role];
  return [Math.min(a.width-1,Math.round(Math.max(0,event.clientX-r.left)*a.width/r.width)),
          Math.min(a.height-1,Math.round(Math.max(0,event.clientY-r.top)*a.height/r.height))];
}
function imageClick(event){
  if(!state.doc)return;
  const xy=imageCoordinate(event);
  if(state.mode==="probe"){
    request(path("/probe"),"POST",{probe_kind:"source",point:xy,role:state.role,window:1})
      .then(({probe})=>$("#pixel-values").textContent=probe.valid?`${probe.x}, ${probe.y} · RGBA ${probe.rgba.join(" / ")}`:`${probe.x}, ${probe.y} · no source support`)
      .catch((e)=>status(e.message,true));
    return;
  }
  if(state.mode==="pairs"){
    const moving=$("[data-option=moving_role]")?.value||Object.keys(state.doc.assets).find((key)=>key!=="reference");
    if(!moving){status("Attach a moving original first.",true);return;}
    if(state.role==="reference"){state.pendingPair=xy;state.role=moving;}
    else if(state.pendingPair){
      const pairs=state.config.pairs||[];
      state.config.pairs=[...pairs,{base:state.pendingPair,moving:xy,label:"P"+(pairs.length+1)}];
      state.pendingPair=null;state.role="reference";status(state.config.pairs.length+" marked pairs");
    }
    renderSources();viewOriginal();return;
  }
  if((state.mode==="line"||state.mode==="scale")&&state.role!=="reference"){
    status("Use the reference original for this guide.",true);return;
  }
  if(!state.fragment){state.fragment=xy;status("Choose the second original point.");pin($("#image-guide"),xy,paint.cyan,"",5);return;}
  const a=state.fragment;
  state.fragment=null;
  if(state.mode==="box"){
    const width=Math.abs(a[0]-xy[0])+1,height=Math.abs(a[1]-xy[1])+1;
    if(width<2||height<2){status("Choose a larger work frame.",true);return;}
    const box={x:Math.min(a[0],xy[0]),y:Math.min(a[1],xy[1]),width,height};
    state.config[state.role==="reference"?"box":"moving_box"]=box;
    status(`Work frame ${width} × ${height} px.`);
  }else if(state.mode==="line"){
    state.config.line_start=a;state.config.line_end=xy;status("Source guide set.");
  }else if(state.mode==="scale"){
    const size=+($("#ruler-mm")?.value||0)||state.config.scale?.length_mm||25;
    state.config.scale={origin:a,end:xy,length_mm:size};
    status("Ruler endpoints set. Enter the known physical distance.");
    renderOptions();
  }
  drawGuides();
}
function display(value){
  if(value===null||value===undefined)return "—";
  if(Array.isArray(value))return value.map(display).join(" · ");
  if(typeof value==="object")return JSON.stringify(value);
  if(typeof value==="boolean")return value?"yes":"no";
  return String(value);
}
function charts(points){
  if(!points?.length)return null;
  const x=points.map((p)=>p[0]).filter(Number.isFinite);
  const y=points.map((p)=>p[1]).filter(Number.isFinite);
  if(!x.length||!y.length)return null;
  const xx=[Math.min(...x),Math.max(...x)],yy=[Math.min(...y),Math.max(...y)];
  const a=(t)=>9+300*(t-xx[0])/Math.max(xx[1]-xx[0],1e-4);
  const b=(t)=>61-50*(t-yy[0])/Math.max(yy[1]-yy[0],1e-4);
  const canvas=svg("svg",{viewBox:"0 0 320 69",role:"img"});
  canvas.append(svg("path",{d:"M 8 8 V 61 H 312",fill:"none",stroke:"#4a6260","stroke-width":"1"}));
  let d="",first=true;
  for(const [p,q] of points){
    if(!Number.isFinite(p)||!Number.isFinite(q)){first=true;continue;}
    d+=(first?" M ":" L ")+a(p).toFixed(2)+" "+b(q).toFixed(2);
    first=false;
  }
  canvas.append(svg("path",{d,fill:"none",stroke:"#8be7c8","stroke-width":"1.6"}));
  return canvas;
}
function renderResult(data) {
  state.measure=data;
  $("#results-title").textContent=data.title;
  $("#source-summary").textContent=(data.note_sources||[]).map((name)=>roles[name]||name).join(" · ");
  $("#metrics").replaceChildren();
  for(const metric of data.metrics){
    const card=node("div",null,"metric"),value=node("b",display(metric.value));
    if(metric.units)value.append(node("small",metric.units));
    card.append(node("span",metric.name),value);$("#metrics").append(card);
  }
  $("#traces").replaceChildren();
  for(const curve of data.profiles||[]){
    const plot=charts(curve.points);
    if(!plot)continue;
    const frame=node("div",null,"trace");
    frame.append(node("span",curve.label),plot);$("#traces").append(frame);
  }
  const container=$("#result-data");container.replaceChildren();
  if(data.rows.length){
    const keys=[...new Set(data.rows.flatMap((row)=>Object.keys(row)))];
    const table=node("table"),head=node("thead"),body=node("tbody"),labels=node("tr");
    for(const k of keys)labels.append(node("th",k));
    head.append(labels);
    for(const row of data.rows){
      const tr=node("tr");
      for(const k of keys)tr.append(node("td",display(row[k])));
      body.append(tr);
    }
    table.append(head,body);container.append(table);
  }
  $("#result-notes").textContent=data.notes.join(" ");
  drawGuides();
  controlsBusy();
}
async function previewCurrent(){
  const image=await request(path("/preview/"+state.tool),"POST",mergeControls(),"blob");
  if(state.preview)URL.revokeObjectURL(state.preview);
  state.preview=URL.createObjectURL(image);
  $("#preview-image").src=state.preview;
  $("#preview-image").hidden=false;
  $("#show-original").classList.remove("active");
  $("#show-result").classList.add("active");
  $("#empty-stage").hidden=true;$("#image-wrap").hidden=true;
}
async function measure(){
  const inputs=mergeControls();
  const {result}=await request(path("/measure/"+state.tool),"POST",inputs);
  state.saved=null;
  $("#adopt-buttons").replaceChildren();
  $("#verify-panel").hidden=true;
  renderResult(result);
  if(result.value.preview)await previewCurrent();
  else viewOriginal();
  status(result.metrics.length?"Read complete.":"No measurements for this frame.");
}
function renderReadings(){
  const out=$("#saved-readings");out.replaceChildren();
  if(!state.doc?.readings.length){out.append(node("p","No saved measurements."));return;}
  for(const item of state.doc.readings){
    const row=node("div",null,"saved-row"),check=node("input"),label=node("button",item.title);
    check.type="checkbox";check.setAttribute("aria-label","Select "+item.title);check.checked=state.picked.has(item.key);
    check.addEventListener("change",()=>check.checked?state.picked.add(item.key):state.picked.delete(item.key));
    label.addEventListener("click",()=>task(()=>openReading(item.key),"Opening saved reading"));
    row.append(check,label);
    if(item.adopted_as.length)row.append(node("span","Adopted"));
    if(!item.current_sources)row.append(node("span","Earlier sources"));
    const links=node("div",null,"links");
    for(const [kind,text] of [["proof","PNG"],["csv","CSV"],["docket","Report"],...([...['plate','sheet','paired','oblique','filmset']].includes(item.tool)?[[item.tool==='plate'?"film":item.tool,item.tool==="sheet"?"Actual-size PDF":item.tool==="filmset"?"Film set ZIP":"Image output"]]:[])]){
      const a=node("a",text);a.href=path(`/readings/${item.key}/download/${kind}`);links.append(a);
    }
    row.append(links);out.append(row);
  }
}
function showAdoption(entry){
  const area=$("#adopt-buttons");area.replaceChildren();
  for(const purpose of entry.data.value?.adoptable_as||[]){
    const label=purpose.startsWith("placement_")?"Adopt placement":purpose.startsWith("paper_")?"Adopt paper base":purpose==="scale"?"Adopt ruler":purpose==="sheet"?"Adopt press sheet":"Adopt this reading";
    const button=node("button",label);
    button.dataset.purpose=purpose;
    button.addEventListener("click",()=>task(async()=>{
      const data=await request(path("/adopt/"+purpose),"PUT",{reading:entry.key,revision:state.doc.job.revision});
      loadDocument(data,true);
      showAdoption(entry);
      status("Reading adopted.");
    },"Applying reading"));
    area.append(button);
  }
}
function metricCards(container,metrics){
  container.replaceChildren();
  for(const metric of metrics){
    const card=node("div",null,"metric"),value=node("b",display(metric.value));
    if(metric.units)value.append(node("small",metric.units));
    card.append(node("span",metric.name),value);container.append(card);
  }
}
function dataTable(container,rows){
  container.replaceChildren();
  if(!rows?.length)return;
  const keys=[...new Set(rows.flatMap((row)=>Object.keys(row)))];
  const table=node("table"),head=node("thead"),body=node("tbody"),labels=node("tr");
  for(const k of keys)labels.append(node("th",k));
  head.append(labels);
  for(const row of rows){
    const tr=node("tr");
    for(const k of keys)tr.append(node("td",display(row[k])));
    body.append(tr);
  }
  table.append(head,body);container.append(table);
}
function updateVerifyPanel(entry){
  const panel=$("#verify-panel");
  const show=Boolean(entry&&entry.tool==="wheel"&&state.doc);
  panel.hidden=!show;
  if(!show)return;
  panel.classList.remove("accept","reject");
  $("#verify-metrics").replaceChildren();
  $("#verify-data").replaceChildren();
  $("#verify-notes").textContent="";
  renderVerifyLast(entry);
}
function renderVerifyLast(entry){
  const summary=$("#verify-summary");
  if(!entry.data.value?.qualified){
    summary.textContent="This ticket signed no carriage setting, so it cannot be accepted.";
    return;
  }
  const proof=state.doc?.job.assets.proof;
  const parts=[`Signed setting ${entry.data.value.signed_setting} · right wheel center ${entry.data.value.right_wheel_center_mm} mm from the guide start.`];
  const last=(state.doc.events||[]).find((e)=>e.event_type==="wheel_verified"&&e.details?.reading===entry.key);
  if(last){
    parts.push(`Last verified ${last.moment} against photo ${last.details.proof_asset}: midpoint ${last.details.observed_second_mark_mid_mm} mm, difference ${last.details.difference_mm} mm — ${last.details.accepted?"accepted":"not accepted"}.`);
    if(proof&&last.details.proof_asset!==proof)parts.push("The returned photo changed since then — run Verify against the new photo before accepting this ticket.");
  }else parts.push("Not verified yet.");
  if(!proof)parts.push("Attach the returned first-piece photo as Actual proof photo, then run Verify.");
  summary.textContent=parts.join(" ");
}
function renderVerification(v){
  const panel=$("#verify-panel");
  panel.classList.toggle("accept",v.accepted);
  panel.classList.toggle("reject",!v.accepted);
  metricCards($("#verify-metrics"),[
    {name:"Verdict",value:v.accepted?"Accepted":"Not accepted"},
    {name:"Observed 2nd mark midpoint",value:v.observed_second_mark_mid_mm,units:"mm"},
    {name:"Signed right wheel center",value:v.right_wheel_center_mm,units:"mm"},
    {name:"Difference",value:v.difference_mm,units:"mm"},
    {name:"Tolerance",value:v.tolerance_mm,units:"mm"},
    {name:"Complete marks read",value:v.complete_marks},
  ]);
  dataTable($("#verify-data"),v.marks);
  $("#verify-notes").textContent=v.message+" The same Plate transfer line is rerun on the returned photo with the ticket's original guide and ruler.";
  status(v.message,!v.accepted);
}
async function runVerify(){
  const entry=state.saved;
  if(!entry||entry.tool!=="wheel")throw new Error("Open a saved pressure wheel ticket first.");
  const {verification,events}=await request(path(`/readings/${entry.key}/verify`),"POST",{});
  state.doc.events=events;
  renderVerification(verification);
  renderVerifyLast(entry);
}
async function openReading(id){
  const {reading}=await request(path("/readings/"+id));
  selectTool(reading.tool);
  state.saved=reading;
  state.opts=reading.method.options||{};
  renderOptions();
  renderResult(reading.data);
  showAdoption(reading);
  updateVerifyPanel(reading);
  status("Showing saved measurements.");
}
async function saveReading(){
  const body={inputs:mergeControls(),revision:state.doc.job.revision,title:$("#reading-title").value};
  const {reading,document}=await request(path("/readings/"+state.tool),"POST",body);
  renderResult(reading.data);
  state.saved=reading;
  loadDocument(document,true);
  showAdoption(reading);
  updateVerifyPanel(reading);
  if(reading.data.value.preview)await previewCurrent();
  status("Reading saved.");
}
function uploadRole(role){
  state.attach=role;
  $("#attach-file").value="";
  $("#attach-file").click();
}
async function upload(file){
  const data=new FormData();
  data.set("image",file);
  const {asset}=await request("/api/sources","POST",data);
  return asset.key;
}
async function createJob(event){
  event.preventDefault();
  await task(async()=>{
    const assets={};
    for(const name of Object.keys(roles)){
      const f=$("#new-"+name).files[0];
      if(f) assets[name]=await upload(f);
    }
    const doc=await request("/api/jobs","POST",{title:$("#new-title").value,assets});
    $("#job-dialog").close();
    loadDocument(doc);
    status("Press job opened.");
  },"Importing originals",true);
}
async function library(){
  const dialog=$("#job-dialog");
  $("#new-job-form").hidden=true;$("#settings-form").hidden=true;$("#job-list").hidden=false;$("#dialog-title").textContent="Press library";dialog.showModal();
  const {jobs}=await request("/api/jobs");
  const list=$("#job-list");list.replaceChildren();
  if(!jobs.length)list.append(node("p","No press jobs saved."));
  for(const j of jobs){
    const button=node("button",j.title+" · "+Object.keys(j.assets).length+" originals");
    button.addEventListener("click",()=>task(async()=>{
      const doc=await request("/api/jobs/"+j.key);
      dialog.close();loadDocument(doc);
      status("Press job opened.");
    },"Opening job",true));
    list.append(button);
  }
}
async function demo(){
  const doc=await request("/api/demo","POST",{});
  loadDocument(doc);
  await measure();
}
function applyPreset(){
  const preset=state.doc?.job.settings.sample_presets?.[state.tool];
  if(!preset)return;
  for(const [name,setting] of Object.entries(preset)){
    if(name==="options") state.opts={...state.opts,...setting};
    else state.config[name]=structuredClone(setting);
  }
  renderOptions();viewOriginal();status("Sample guide and settings applied.");
}
function downloadFile(blob,name){
  const url=URL.createObjectURL(blob);
  const a=document.createElement("a");a.download=name;a.href=url;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),400);
}
function editSetup(){
  const job=state.doc.job;
  $("#dialog-title").textContent="Job and ink setup";
  $("#job-list").hidden=true;
  $("#new-job-form").hidden=true;
  $("#settings-form").hidden=false;
  $("#edit-title").value=job.title;
  $("#ink-controls").replaceChildren();
  for(const ink of job.inks){
    const row=node("div",null,"ink-field");
    row.dataset.role=ink.role;
    const name=node("input");name.type="text";name.maxLength=48;name.value=ink.title;
    name.setAttribute("aria-label",roles[ink.role]+" ink name");
    const hue=node("input");hue.type="color";hue.value="#"+ink.color.map((x)=>x.toString(16).padStart(2,"0")).join("");
    hue.setAttribute("aria-label",roles[ink.role]+" ink color");
    const strength=node("input");strength.type="number";strength.min=0;strength.max=1;strength.step=.01;strength.value=ink.strength;
    strength.setAttribute("aria-label",roles[ink.role]+" opacity");
    row.append(name,hue,strength);
    $("#ink-controls").append(row);
  }
  status("",false,true);
  $("#job-dialog").showModal();
}
function saveSetup(event){
  event.preventDefault();
  task(async()=>{
    const job=state.doc.job;
    const inks={};
    for(const row of $$("#ink-controls .ink-field")){
      const [name,hue,opacity]=[...row.querySelectorAll("input")];
      inks[row.dataset.role]={title:name.value,color:[1,3,5].map((index)=>parseInt(hue.value.slice(index,index+2),16)),strength:Number(opacity.value)};
    }
    const settings={...job.settings};
    if($("#retain-guide").checked) Object.assign(settings,state.config);
    const doc=await request(path(),"PUT",{title:$("#edit-title").value,settings,inks,revision:job.revision});
    $("#job-dialog").close();
    loadDocument(doc,true);
    status("Job setup saved.");
  },"Saving the job setup",true);
}
async function compare(){
  if(state.picked.size!==2) throw new Error("Select two saved readings.");
  const {result}=await request(path("/compare"),"POST",{readings:[...state.picked]});
  renderResult(result);
  $("#save-reading").disabled=true;
  status(result.value.compare_reason);
  $("#results-title").scrollIntoView({block:"nearest"});
}

function hook(){
  $("#tool-search").addEventListener("input",renderTools);
  $("#job-settings").addEventListener("click",editSetup);
  $("#settings-form").addEventListener("submit",saveSetup);
  $("#compare").addEventListener("click",()=>task(compare,"Comparing stored evidence"));
  for(const item of $$("[data-mode]"))item.addEventListener("click",()=>pickMode(item.dataset.mode));
  $("#image-guide").addEventListener("click",imageClick);
  $("#show-original").addEventListener("click",viewOriginal);
  $("#show-result").addEventListener("click",()=>task(async()=>{await previewCurrent();status("Preview ready.");},"Rendering preview"));
  $("#measure-form").addEventListener("submit",(e)=>{e.preventDefault();task(measure,"Reading original evidence");});
  $("#save-reading").addEventListener("click",()=>task(saveReading,"Saving reading"));
  $("#verify-run").addEventListener("click",()=>task(runVerify,"Verifying returned photo"));
  $("#advanced").addEventListener("click",()=>{$("#advanced-options").hidden=!$("#advanced-options").hidden;});
  $("#preset").addEventListener("click",applyPreset);
  $("#load-demo").addEventListener("click",()=>task(demo,"Opening sample plates"));
  $("#empty-demo").addEventListener("click",()=>task(demo,"Opening sample plates"));
  $("#open-job").addEventListener("click",()=>library().catch((e)=>status(e.message,true,true)));
  $("#new-job").addEventListener("click",()=>{
    $("#dialog-title").textContent="New press job";$("#new-job-form").hidden=false;$("#settings-form").hidden=true;$("#job-list").hidden=true;
    $("#new-job-form").reset();$("#job-dialog").showModal();status("",false,true);
  });
  $("#close-dialog").addEventListener("click",()=>$("#job-dialog").close());
  $("#new-job-form").addEventListener("submit",createJob);
  $("#attach-file").addEventListener("change",()=>{
    const f=$("#attach-file").files[0],role=state.attach;
    if(!f||!role)return;
    task(async()=>{
      const key=await upload(f);
      const result=await request(path("/sources/"+role),"PUT",{asset:key,revision:state.doc.job.revision});
      loadDocument(result);state.role=role;renderSources();viewOriginal();status("Original imported.");
    },"Importing original");
  });
  $("#bundle").addEventListener("click",()=>task(async()=>{
    if(!state.picked.size)throw new Error("Select at least one saved reading.");
    const data=await request(path("/proof-bundle"),"POST",{readings:[...state.picked],include_originals:true},"blob");
    downloadFile(data,"plateweave-proof-package.zip");
    status("Original sources and readings exported.");
  },"Preparing proof package"));
}
async function start(){
  hook();
  const {tools}=await request("/api/tools");
  state.tools=tools;
  selectTool("overlay");
  const prior=location.hash.slice(1);
  if(/^[0-9a-f]{24}$/.test(prior)){
    const doc=await request("/api/jobs/"+prior).catch(()=>null);
    if(doc)loadDocument(doc);
  }
  renderReadings();
}
start().catch((e)=>status(e.message,true));
