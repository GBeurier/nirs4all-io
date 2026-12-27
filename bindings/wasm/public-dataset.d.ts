export type NestedArray<T> = T | NestedArray<T>[];
export interface ArrayRecord<T=number|string|boolean|null> {dtype:string;shape:number[];values:NestedArray<T>;}
export interface TensorSourceRecord {name:string;sample_ids:string[];representation_id:string;axes:string[];feature_names:string[]|null;axis_units:Record<string,string|null>;axis_coordinates:Record<string,(number|string)[]>;array:ArrayRecord;presence_mask?:ArrayRecord<boolean>;}
export interface RaggedSeriesSourceRecord {source_kind:'ragged_series';name:string;sample_ids:string[];representation_id:'series_mv';axes:['sample','time','variable'];array:ArrayRecord<number>;offsets:ArrayRecord<number>;time_coordinates:ArrayRecord<number>|null;channel_names:string[]|null;time_unit:string|null;presence_mask:ArrayRecord<boolean>;}
/** Named columns, one text, number, boolean or null for each sample. */
export type MetadataColumns = Record<string,(string|number|boolean|null)[]>;
export interface MultimodalDatasetRecord {schema:'nirs4all.multimodal-dataset';schema_version:1;name:string;sample_ids:string[];source_alignment?:'strict'|'left';sources:(TensorSourceRecord|RaggedSeriesSourceRecord)[];y:ArrayRecord|null;target_names?:string[];target_mask?:ArrayRecord<boolean>|null;task_type?:'regression'|'classification'|null;groups:ArrayRecord|null;partitions:ArrayRecord<string>;independent_unit_ids?:string[];repetition_ids?:string[];metadata?:MetadataColumns;}
export interface DatasetRecord {schema:'nirs4all.dataset.v1'|'nirs4all.dataset.v2';schema_version:1|2;dataset:MultimodalDatasetRecord;origin_ids:string[];fold_ids:(string|null)[];/** Nobody named the rows: `s0`, `s1` are their numbers. A list has the names that nobody gave. */numbered_rows?:boolean|string[];}
export interface SourceSchema {representation_id:string;input_shape:number[];dtype:string;identity:string;}
export interface U07RawSources {sample_ids:string[];source_schemas:Record<string,SourceSchema>;sources:Record<string,{sample_ids:string[];descriptor:SourceSchema;shape:number[];data?:number[];rows?:[number|string,string][]}>;}
export function normalizeDataset(value:DatasetRecord):DatasetRecord;
export interface DatasetOptions {sampleIds?:string[];sample_ids?:string[];y?:(number|string|null)[]|(number|string|null)[][];targetMask?:boolean[]|boolean[][];representations?:Record<string,string>;featureNames?:Record<string,string[]>;axisUnits?:Record<string,Record<string,string|null>>;axisCoordinates?:Record<string,Record<string,(number|string)[]>>;partitions?:('train'|'test'|'val'|'predict')[];groups?:(string|number)[];independentUnitIds?:string[];repetitionIds?:string[];metadata?:MetadataColumns;name?:string;sourceAlignment?:'strict'|'left';targetNames?:string[];taskType?:'regression'|'classification';originIds?:string[];foldIds?:(string|null)[];}
export class Dataset {constructor(value:DatasetRecord);static fromSources(sources:Record<string,NestedArray<number|string>|RaggedSeriesSourceRecord>,options:DatasetOptions):Dataset;readonly record:DatasetRecord;readonly sampleIds:string[];toJSON():DatasetRecord;toMatrixRegression(sourceId:string):{X:number[][];y:number[][]|null;sample_ids:string[];partitions:string[];target_names:string[];task_type:'regression'|'classification';groups:(string|number)[]|null;origin_ids:string[];fold_ids:(string|null)[];independent_unit_ids:string[]|null;repetition_ids:string[]|null;metadata?:MetadataColumns};toMaskedMatrixRegression(sourceId:string):ReturnType<Dataset['toMatrixRegression']>&{target_mask:NestedArray<boolean>|null};toDenseRegression(sourceId:string):{X:number[][];y:number[];sample_ids:string[];partitions:string[];target_names:string[];groups:(string|number)[]|null;origin_ids:string[];fold_ids:(string|null)[];independent_unit_ids:string[]|null;repetition_ids:string[]|null;metadata?:MetadataColumns};}
export function dataset(value:DatasetRecord|Dataset|Record<string,NestedArray<number|string>>,options?:DatasetOptions):Dataset;
export function u07Sources(value:DatasetRecord|Dataset):U07RawSources;
export function compatibleSchemas(current:Record<string,SourceSchema>,saved:Record<string,SourceSchema>):Record<string,SourceSchema>;
export function multimodalRuntimeInput(value:DatasetRecord|Dataset,digest:(bytes:Uint8Array)=>string):U07RawSources&{source_ids:string[];coordinator_relations:{records:Record<string,unknown>[]};data_content_fingerprint:string};
export function publicSourceSchema(value:DatasetRecord|Dataset,sourceId:string):Record<string,unknown>;

export function canonicalContentTree(value:unknown):unknown[];
export function canonicalContentBytes(value:unknown):Uint8Array;
export function datasetContentBytes(value:DatasetRecord|Dataset):Uint8Array;
export function canonicalSourceSchema(value:SourceSchema):SourceSchema;
export function metadataNumber(value:number|string):number;
export interface NativeSourceProjection {source_id:string;sample_ids:string[];array:ArrayRecord<number>;feature_names:string[];presence_encoded:boolean;}
export function projectedMatrixDataset(input:DatasetRecord|Dataset,projections:NativeSourceProjection[],digest:(bytes:Uint8Array)=>string):{record:DatasetRecord;provenance:Record<string,unknown>};
