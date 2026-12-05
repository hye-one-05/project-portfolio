const {spawnSync}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'..');
for(const file of fs.readdirSync(path.join(root,'tests')).filter(x=>x.endsWith('.cjs')).sort()){
 process.stdout.write(`\n${file}\n`);
 const result=spawnSync(process.execPath,[path.join(root,'tests',file)],{cwd:root,env:process.env,stdio:'inherit',windowsHide:true});
 if(result.status!==0)process.exit(result.status||1);
}
