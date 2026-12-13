require 'minitest/autorun'
require_relative '../lib/citron/loop_policy'

class LoopPolicyTest < Minitest::Test
  def batch(*results)
    calls = results.each_index.map do |i|
      {'id'=>i.to_s,'function'=>{'name'=>'bash','arguments'=>{'command'=>'test'}}}
    end
    [{'role'=>'assistant','tool_calls'=>calls}] + results.each_with_index.map do |result,i|
      {'role'=>'tool','tool_call_id'=>i.to_s,'content'=>''}.merge(result)
    end
  end

  def mode(messages) = Citron::LoopPolicy.resolve(messages).first

  def test_parallel_failures_and_retries
    error = {'exitCode'=>1}
    success = {'exit_code'=>0}
    [batch(error,success),batch(success,error)].each do |history|
      assert_equal 2,mode(history)
      assert_equal 1,mode(history+batch(success))
    end
  end

  def test_explicit_status_precedes_terminal_text
    assert_equal 1,mode(batch({'content'=>'Command exited with code 2','isError'=>false}))
    assert_equal 2,mode(batch({'content'=>'ok','success'=>false}))
    assert_equal 2,mode(batch({'content'=>'{"exit_code":17}'}))
    assert_equal 2,mode(batch({'content'=>'FAILED (failures=1)'}))
    assert_equal 2,mode(batch({'content'=>'=== 1 failed, 2 passed in 0.21s ==='}))
    assert_equal 1,mode(batch({'content'=>'0 failed, 1 passed'}))
    assert_equal 1,mode(batch({'content'=>'{"success":false'}))
  end

  def test_ignore_unmatched_tool_results
    history = batch({'isError'=>true})
    history.last['tool_call_id'] = 'other'
    assert_equal 1,mode(history)
    assert_equal 1,mode(history.drop(1))
  end
end
