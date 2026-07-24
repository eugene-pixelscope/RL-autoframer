const trajectoryButtons=[...document.querySelectorAll('[data-variant]')];
async function trajectoryState(){
  try{
    const value=await fetch('/api/training/trajectories',{cache:'no-store'}).then(r=>r.json());
    const jobs=value.jobs||{};
    document.getElementById('trajectoryJobs').innerHTML=['best','final'].map(name=>{
      const job=jobs[name]||{status:'idle',message:'not generated'};
      const progress=/trajectory\s+(\d+)\/(\d+)/.exec(job.message||''),detail=progress?`${Number(progress[1]).toLocaleString()} / ${Number(progress[2]).toLocaleString()}`:'';
      return `<div class="trajectoryJob ${job.status}"><b>V1-${name.toUpperCase()} · ${job.status.toUpperCase()}</b><span>${detail}</span></div>`;
    }).join('');
    for(const button of trajectoryButtons)button.disabled=jobs[button.dataset.variant]?.status==='running';
  }catch(error){document.getElementById('trajectoryJobs').textContent='trajectory service offline'}
}
for(const button of trajectoryButtons)button.addEventListener('click',async()=>{
  button.disabled=true;
  const response=await fetch('/api/training/trajectories',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({variant:button.dataset.variant}),
  });
  if(!response.ok){const value=await response.json();alert(value.error||'generation failed')}
  trajectoryState();
});
trajectoryState();setInterval(trajectoryState,1500);
