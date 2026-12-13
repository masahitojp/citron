require 'minitest/autorun'
require 'json'
require 'open3'
require 'tempfile'
require 'rbconfig'
require_relative '../diagnostics/verifier_trace'

class PipelineReportTest < Minitest::Test
  def report(diverge:false,forecast:nil)
    a = {stages:%w[inject forecast],host_ms:3.0}
    b = {stages:%w[restore trunk head],host_ms:7.0}
    row = {width:3,accepted:1,round_ms:11.0,draft_ms:3.2,lattice_ms:3.1,inputs_ms:0.2,accept_ms:0.1,submissions:[a,b]}
    live = {pipeline:true,passes:1,file:'prompt',run:1,replay:false,sha256:'digest',rows:[row],
            output:3,decode_ms:11.0,thread_ms:0.9,gc_ms:0.0,gc_count:0,allocated:12}
    events = [a.merge(submit_ms:0.1,wait_ms:2.9,gpu_start_ms:100.0,gpu_end_ms:102.5,gpu_ms:{inject:0.5,forecast:2.0}),
              b.merge(submit_ms:0.2,wait_ms:6.8,gpu_start_ms:103.5,gpu_end_ms:110.0,gpu_ms:{restore:0.5,trunk:5.0,head:1.0})]
    events.first[:forecast] = forecast if forecast
    replay = live.merge(replay:true,rows:[row.merge(submissions:events,accepted:diverge ? 0 : 1)])
    Tempfile.create('pipeline') do |f|
      f.puts JSON.generate(live),JSON.generate(replay)
      f.flush
      Open3.capture3(RbConfig.ruby,File.expand_path('../diagnostics/report-pipeline',__dir__),f.path)
    end
  end

  def test_trunk_intervals_count_overlaps_once_and_preserve_gaps
    groups = [['projection',0,3000],['gate',2000,5000],['down',6000,7000]]
    trace = VerifierTrace.account(groups)
    assert_in_delta 0.007,trace[:span_ms],1e-8
    assert_equal({'projection'=>0.003,'gate'=>0.002,'down'=>0.001,'gap'=>0.001},trace[:stages_ms])
    assert_raises(RuntimeError) { VerifierTrace.account([['broken',2000,1000]]) }
  end

  def test_wait_overlaps_gpu_work
    text,err,status = report
    assert status.success?,err
    assert_includes text,'1.000 outside queue calls'
    assert_includes text,'0.300 submit, 9.700 wait'
    assert_includes text,'replay GPU spans: 9.000 (81.82%'
    assert_includes text,'between submissions: 1.000'
  end

  def test_forecast_breakdown_is_not_added_to_queue_spans
    text,err,status = report(forecast:{span_ms:1.8,stages_ms:{attention:0.7,output:1.1}})
    assert status.success?,err
    assert_includes text,'1.800 ms per forecast (1 calls, excludes bypass)'
    assert_includes text,'replay GPU spans: 9.000'
    _,err,status = report(forecast:{span_ms:1.8,stages_ms:{attention:0.7}})
    refute status.success?
    assert_includes err,'Invalid forecast span'
  end

  def test_rejects_changed_prefix
    _,err,status = report(diverge:true)
    refute status.success?
    assert_includes err,'Diverged'
  end
end
