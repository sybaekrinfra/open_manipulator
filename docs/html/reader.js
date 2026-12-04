document.querySelector('#print').addEventListener('click',()=>window.print());
document.querySelector('#search').addEventListener('input',event=>{
  const results=document.querySelector('#results');results.replaceChildren();
  const query=event.target.value.trim().toLocaleLowerCase();if(query.length<2)return;
  const hits=(window.DOC_SEARCH||[]).filter(page=>page.text.toLocaleLowerCase().includes(query));
  for(const page of hits){const a=document.createElement('a');a.href=page.filename;a.textContent=page.title;results.append(a);}
  if(!hits.length)results.textContent='검색 결과가 없습니다.';
});
for(const pre of document.querySelectorAll('pre')){
  const button=document.createElement('button');button.className='copy';button.type='button';button.textContent='복사';
  button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(pre.querySelector('code').textContent);button.textContent='복사됨';}catch{button.textContent='텍스트를 선택해 복사';}setTimeout(()=>button.textContent='복사',1800);});pre.append(button);
}
