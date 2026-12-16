import {test} from 'node:test'
import assert from 'node:assert/strict'
import {lookup} from './demo.js'
test('引用讲义编号',()=>assert.match(lookup('相机焦距')[0],/A1/))
test('拒绝无关问题',()=>assert.deepEqual(lookup('烘焙面包'),[]))
test('空查询',()=>assert.deepEqual(lookup(''),[]))
