"""Audit completed pruning archive without altering its original evidence."""
from pathlib import Path
import json,statistics,sys
from pruning_evidence import sha,load,write_new,validate_variant,inventory,compare_pixels,dataset_check
TEAM=Path(__file__).resolve().parents[1]
def main():
 root=TEAM/'results/osediff_pruning_paired10';audit=root/'audit';snapshot=load(audit/'import_record.json')
 assert all(sha(root/n)==h for n,h in snapshot['files_sha256'].items())
 prepared=root/'prepared_sources';source=prepared/'source';manifest=TEAM/'manifests/realsr_pilot10.json'
 assert (prepared/'manifests/realsr_pilot10.json').read_bytes()==manifest.read_bytes()
 dataset_check(manifest,TEAM.parent/'data/realsr_osediff')
 cfg=load(root/'config.json');ref=load(prepared/'reference/config.json');preflight=load(root/'preflight.json')
 assert cfg['pruning_commit']=='39dc0715b260a748f0c7bde7289a3a95776cb6e4'
 for key in ['commit','manifest_sha256','input','hr_dir','merge_lora','warmup','repeats','seed','precision','upscale','process_size','align_method']:assert cfg[key]==ref[key]
 assert cfg['manifest_sha256']==sha(manifest) and not cfg['combined_compression']
 assert preflight['passed'] and preflight['source_commit']==cfg['pruning_commit']
 assert preflight['model_asset_sha256']=={k:v for k,v in load(prepared/'reference/environment.json')['model_file_sha256'].items() if '/.cache/' not in k}
 prompts=load(prepared/'reference/prompts.json');names=sorted(prompts)
 exported=load(root/'shared_quality/per_image.json');table={r['filename']:r for r in exported}
 runner=root/'pruning_paired_runner_used.py';patch=load(root/'scale_compatibility_patch.json')
 assert sha(runner)==patch['patched_sha256']
 assert sha(prepared/'scripts/pruning_paired_runner.py')==patch['original_sha256']
 report={'variants':{},'source_sha256':{n:h for n,h in inventory(source).items() if n.endswith('.py')},
         'actual_executed_runner_sha256':sha(runner),'prepared_unpatched_runner_sha256':patch['original_sha256'],
         'configuration_limitations':snapshot['known_limitations'],
         'effective_execution_output_path':'/content/osediff_pruning_paired_20261207_014229_e8b2ba88_retry_2d4700b5',
         'exported_config_output_path':cfg['fresh_output'],'raw_timings_count':0}
 for percent in (0,5,10,20):
  tag=f'pruned_{percent}';d=validate_variant(root/tag,root/(tag+'_metrics.json'),names,prompts,source,runner,allow_legacy=True)
  assert d['ratio']==percent/100
  for name in names:assert sha(root/tag/name)==table[name]['methods'][tag]['prediction_sha256']
  report['variants'][tag]={'predictions':10,'raw_timings':50,'median_of_image_medians_ms':statistics.median(r['median_latency_ms'] for r in d['images']),
                         'model_tensor_bytes':d['model_tensor_bytes'],'unet_tensor_bytes':d['unet_tensor_bytes']}
  report['raw_timings_count']+=50
  for key,v in report['variants'][tag].items():
   if key not in ('predictions','raw_timings'):assert load(root/'efficiency_summary.json')[str(percent)][key]==v
 # Successful 5% smoke was the fixed attempt; preserve failed smoke_5 separately.
 smoke5=load(root/'fixed5_6df63f0a/metrics.json');assert len(smoke5['images'])==1 and len(smoke5['images'][0]['latency_ms'])==5
 assert (root/'fixed5_6df63f0a/run.log').is_file()
 report['successful_smoke_location']='fixed5_6df63f0a'
 report['repeat_control_reported']=load(root/'control_repeat_comparison.json')
 report['fresh_vs_historical']={n:compare_pixels(TEAM/'results/osediff_paired10/baseline'/n,root/'pruned_0'/n) for n in names}
 report['smoke0_vs_ten_pair0']=compare_pixels(root/'smoke_0'/names[0],root/'pruned_0'/names[0])
 report['limitations']=['Archived metrics do not independently hash the runner; association is supported by executed notebook, archived runner and patch metadata.',
                       'Repeat-control variability was observed; its precise cause is not proven. No historical equality gate.',
                       'Retry config retained stale pre-retry path and INT8 method text. Originals preserved; audit records actual retry path.']
 write_new(audit/'structural_audit.json',report)
 print('All four variants validated: 40 predictions, 200 timings; historical config/provenance issues recorded.')
if __name__=='__main__':main()
