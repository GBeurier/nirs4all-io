import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {Dataset,normalizeDataset,publicSourceSchema} from '../public-dataset.mjs';
const fixture=new URL('../../../tests/fixtures/public-dataset-v2.json',import.meta.url),golden=new URL('../../../tests/fixtures/public-dataset-v2-normalized.json',import.meta.url);
const read=()=>JSON.parse(fs.readFileSync(fixture));
test('v2 ragged IDs, offsets, missing sources and masks match Rust/Python transport',()=>{
 const cohort=new Dataset(read());assert.deepEqual(cohort.record,JSON.parse(fs.readFileSync(golden)));
 assert.throws(()=>cohort.toMatrixRegression('matrix'),/observed/);
 assert.deepEqual(cohort.toMaskedMatrixRegression('matrix').y,[[1,0],[2,4],[3,6],[0,8]]);
 assert.deepEqual(publicSourceSchema(cohort,'series').shape,[null,null,2]);
 for(const kind of ['offsets','times','target','v1']){const wrong=read();if(kind==='offsets')wrong.dataset.sources[1].offsets.values[2]=4;else if(kind==='times')wrong.dataset.sources[1].time_coordinates.values[1]=0;else if(kind==='target')wrong.dataset.target_mask.values[0][1]=true;else{wrong.schema='nirs4all.dataset.v1';wrong.schema_version=1;}assert.throws(()=>normalizeDataset(wrong));}
});
test('matrix multi-y preserves columns and explicit class labels reject float32 loss',()=>{
 const value=JSON.parse(fs.readFileSync(golden));value.dataset.sources.pop();value.dataset.y.values=[[1,10],[2,20],[3,30],[4,40]];value.dataset.target_mask.values=value.dataset.y.values.map(()=>[true,true]);
 const multi=new Dataset(value);assert.deepEqual(multi.toMatrixRegression('matrix').y,value.dataset.y.values);assert.throws(()=>multi.toDenseRegression('matrix'));
 value.dataset.y={dtype:'int64',shape:[4],values:[0,1,0,1]};value.dataset.target_mask={dtype:'bool',shape:[4],values:[true,true,true,true]};value.dataset.target_names=['class'];value.dataset.task_type='classification';assert.equal(new Dataset(value).toMatrixRegression('matrix').task_type,'classification');assert.throws(()=>new Dataset(value).toDenseRegression('matrix'));
 value.dataset.y.values[0]=16777217;assert.throws(()=>new Dataset(value).toMatrixRegression('matrix'),/float32/);
});

test('native projected features preserve ID joins, source provenance and presence policy',async()=>{
 const {projectedMatrixDataset}=await import('../public-dataset.mjs');const {createHash}=await import('node:crypto');
 const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
 const projections=[{source_id:'matrix',sample_ids:['d','c','b','a'],array:{dtype:'float64',shape:[4,1],values:[[4],[3],[2],[1]]},feature_names:['mean'],presence_encoded:false},{source_id:'series',sample_ids:['a','b','c','d'],array:{dtype:'float64',shape:[4,2],values:[[0,0],[0,0],[4,1],[0,0]]},feature_names:['mean','present'],presence_encoded:false}];
 assert.throws(()=>projectedMatrixDataset(read(),projections,digest),/presence/);projections[1].presence_encoded=true;
 const output=projectedMatrixDataset(read(),projections,digest);assert.deepEqual(output.record.dataset.sources[0].array.values,[[1,0,0],[2,0,0],[3,4,1],[4,0,0]]);assert.equal(output.provenance.source_projections[1].source_schema.time_unit,'s');
 if(process.env.NIRS4ALL_IO_PROJECTION_OUTPUT)fs.writeFileSync(process.env.NIRS4ALL_IO_PROJECTION_OUTPUT,JSON.stringify({input:read(),projections,output}));
 const wrong=read();wrong.dataset.y.dtype='float32';wrong.dataset.y.values[0][1]=1e99;assert.equal(new Dataset(wrong).toMaskedMatrixRegression('matrix').y[0][1],0);wrong.dataset.target_mask.values[0][1]=true;assert.throws(()=>new Dataset(wrong));
});

test('present ragged samples require a point and numeric time storage',()=>{
 const wrong=read();wrong.dataset.sources[1].offsets.values=[0,0,3];
 assert.throws(()=>normalizeDataset(wrong),/packed point/);
 const times=read();times.dataset.sources[1].time_coordinates.dtype='object';
 assert.throws(()=>normalizeDataset(times),/time coordinates/);
});

test('masked independent classifier columns preserve labels and refuse changed observed cells',()=>{
 const value=read();value.dataset.task_type='classification';value.dataset.target_names=['class_a','class_b'];value.dataset.y.dtype='int64';value.dataset.y.values=[[0,null],[1,3],[0,7],[1e99,3]];
 const cohort=new Dataset(value),projected=cohort.toMaskedMatrixRegression('matrix');
 assert.deepEqual(projected.y,[[0,0],[1,3],[0,7],[0,3]]);assert.deepEqual(projected.target_names,['class_a','class_b']);assert.deepEqual(projected.target_mask,value.dataset.target_mask.values);assert.throws(()=>cohort.toMatrixRegression('matrix'));
 value.dataset.y.values[1][1]=16777217;assert.throws(()=>new Dataset(value).toMaskedMatrixRegression('matrix'),/float32/);value.dataset.y.values[1][1]=3;
 value.dataset.target_names=['class_a','class_a'];assert.throws(()=>new Dataset(value));value.dataset.target_names=['class_a','class_b'];
 value.dataset.target_mask.values[0][1]=true;assert.throws(()=>new Dataset(value));
 value.dataset.y.values=[[0,3],[1,3],[0,7],[1,3]];value.dataset.target_mask.values=value.dataset.y.values.map(()=>[true,true]);
 assert.deepEqual(new Dataset(value).toMaskedMatrixRegression('matrix').y,value.dataset.y.values);assert.throws(()=>new Dataset(value).toMatrixRegression('matrix'),/int64 target vector/);
});

test('fromSources writes text classes as they are, without sorting them',()=>{
 const x=[[1,2],[2,3],[3,4]],options={sampleIds:['a','b','c'],taskType:'classification'};
 const cohort=Dataset.fromSources({nir:x},{...options,y:['orge','blé','Avoine🌾']});
 assert.deepEqual(cohort.record.dataset.y,{dtype:'<U7',shape:[3],values:['orge','blé','Avoine🌾']});
 assert.throws(()=>cohort.toMatrixRegression('nir'),/Train on the dataset record to use text classes/);
 const masked=Dataset.fromSources({nir:x},{...options,y:['orge',null,'blé'],targetMask:[true,false,true]});
 assert.deepEqual(masked.record.dataset.y,{dtype:'<U4',shape:[3],values:['orge','','blé']});
 assert.throws(()=>Dataset.fromSources({nir:x},{...options,y:['orge',1,'blé']}),/incompatible with dtype/);
 assert.equal(Dataset.fromSources({nir:x},{...options,y:[0,1,1]}).record.dataset.y.dtype,'int64');
});

test('large declared arrays reach nested-values mismatch without a cell-count cap',()=>{
 const source=read();source.dataset.sources[0].array.shape=[10000,2048];
 assert.throws(()=>normalizeDataset(source),/Array shape differs from values/);
 const targets=read();targets.dataset.target_mask=null;targets.dataset.y.shape=[10000,2048];
 assert.throws(()=>normalizeDataset(targets),/Array shape differs from values/);
});

test('array dimensions still refuse unsafe products, invalid ranks and invalid dimensions',()=>{
 for(const shape of [[2**40,2**20],[],Array(9).fill(1),[-1,2],[1.5,2]]){
  const record=read();record.dataset.sources[0].array.shape=shape;
  assert.throws(()=>normalizeDataset(record),/[Ss]hape|rank/);
 }
});

test('a group can have test rows, but an origin or an independent unit cannot',()=>{
 const shared=label=>{const value=read(),raw=value.dataset;value.origin_ids=['a','b','c','d'];value.fold_ids=['0','0','1',null];
  raw.partitions={dtype:'<U5',shape:[4],values:['train','train','train','test']};raw.groups=null;delete raw.independent_unit_ids;delete raw.repetition_ids;
  if(label==='group')raw.groups={dtype:'<U1',shape:[4],values:['x','x','y','x']};
  if(label==='cut')raw.groups={dtype:'<U1',shape:[4],values:['x','y','x','z']};
  if(label==='origin')value.origin_ids[3]='a';
  if(label==='unit'){raw.independent_unit_ids=['x','y','z','x'];raw.repetition_ids=['1','1','1','2'];}
  return value;};
 assert.deepEqual(new Dataset(shared('group')).record.dataset.groups.values,['x','x','y','x']);
 for(const label of ['cut','origin','unit'])assert.throws(()=>normalizeDataset(shared(label)),/cannot cross partitions or folds/);
});

test('metadata columns match the shared record and its refusals',async()=>{
 const {datasetContentBytes}=await import('../public-dataset.mjs');const {createHash}=await import('node:crypto');
 const shared=JSON.parse(fs.readFileSync(new URL('../../../tests/fixtures/dataset-metadata-v1.json',import.meta.url)));
 const digest=record=>createHash('sha256').update(datasetContentBytes(record)).digest('hex');
 const record=structuredClone(shared.record);assert.equal(digest(record),shared.content_sha256.without);
 record.dataset.metadata=shared.metadata;assert.equal(digest(record),shared.content_sha256.with);
 assert.deepEqual(new Dataset(record).toMatrixRegression('spectra').metadata,shared.metadata);
 assert.ok(!Object.hasOwn(new Dataset(shared.record).toMatrixRegression('spectra'),'metadata'));
 const built=Dataset.fromSources({spectra:[[1,2],[3,4]]},{sampleIds:['a','b'],metadata:{site:['n',null]}});
 assert.deepEqual(built.record.dataset.metadata,{site:['n',null]});
 for(const refused of shared.refused){record.dataset.metadata=refused.metadata;assert.throws(()=>new Dataset(record),error=>error.message.includes(refused.message));}
});

test('a change of the returned arrays leaves the dataset as it is',()=>{
 const cohort=Dataset.fromSources({nir:[[1,2],[3,4]]},{sampleIds:['a','b'],y:[1,2],originIds:['A','B'],foldIds:['F1','F2']}),before=cohort.record;
 for(const name of ['toDenseRegression','toMatrixRegression','toMaskedMatrixRegression'])
  for(const values of Object.values(cohort[name]('nir')))if(Array.isArray(values))values.reverse();
 assert.deepEqual(cohort.record,before);
});
