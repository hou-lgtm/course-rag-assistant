import {Retriever,selectContext} from './retriever.js'
import {pathToFileURL} from 'node:url'
import {readFileSync} from 'node:fs'
const blocks = JSON.parse(readFileSync(new URL('lessons.json',import.meta.url),'utf8'))
const index = new Retriever(blocks)
export function lookup(question){
  const result = index.search(question)
  if(result.coverage < 0.35) return []
  return selectContext(result.hits,{maxBlocks:2}).map(({block,excerpt}) =>
    '['+block.id+'] '+block.sectionTitle+' · '+excerpt)
}
if(process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url){
  console.log(lookup(process.argv.slice(2).join(' ') || '相机焦距').join('\n') || '资料不足')
}
