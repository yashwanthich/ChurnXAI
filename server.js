// Local academic integration: static Node UI + same-origin Python API proxy.
// Demo browser login is NOT backend authorization. Do not expose publicly.
const http=require('http'), fs=require('fs'), path=require('path');
const ROOT=path.join(__dirname,'public');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.csv':'text/csv','.json':'application/json'};
function json(res,status,body){res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(body));}
http.createServer((req,res)=>{
 let parsed;let pathname;try{parsed=new URL(req.url,'http://localhost');pathname=decodeURIComponent(parsed.pathname);}catch{res.writeHead(400);return res.end();}
 if(pathname.startsWith('/api/')){
  const expected={'/api/predict':'POST','/api/model-performance':'GET','/api/health':'GET','/api/churnnet/global-shap':'GET','/api/churnnet/customer-shap':'GET'}[pathname];
  if(!expected)return json(res,404,{error:'Unknown API'});
  if(req.method!==expected)return json(res,405,{error:`Use ${expected}`});
  const upstream=http.request({hostname:'127.0.0.1',port:8001,path:pathname+parsed.search,method:req.method,headers:{'Content-Type':'application/json',...(req.headers['content-length']?{'Content-Length':req.headers['content-length']}:{})}},response=>{res.writeHead(response.statusCode,{'Content-Type':'application/json'});response.pipe(res);});
  upstream.setTimeout(180000,()=>upstream.destroy(new Error('ML API timed out')));
  upstream.on('error',()=>{if(!res.headersSent)json(res,503,{error:'Python model API unavailable. Start ml_backend/app.py on port 8001.'});else res.end();});
  req.pipe(upstream);return;
 }
 const file=path.resolve(ROOT,'.'+(pathname==='/'?'/index.html':pathname));
 if(!file.startsWith(ROOT+path.sep)){res.writeHead(403);return res.end('Forbidden');}
 fs.readFile(file,(err,data)=>{if(err){res.writeHead(404);return res.end('Not found');}res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream'});res.end(data);});
}).listen(8000,'127.0.0.1',()=>console.log('Local dashboard: http://localhost:8000/retention-flow.html'));
