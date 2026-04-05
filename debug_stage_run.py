from run_pipeline import PipelineController, PipelineConfig
import traceback

config = PipelineConfig(mode='full', work_dir='pipeline_outputs', debug=True)
ctrl = PipelineController(config)
try:
    ok = ctrl._run_ligand_features_stage()
    print('OK', ok)
except Exception as e:
    print('EXC', type(e), e)
    traceback.print_exc()
