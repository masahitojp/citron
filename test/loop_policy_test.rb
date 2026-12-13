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

  def attempts(messages) = Citron::LoopPolicy.resolve(messages).last

  def test_parallel_failures_and_retries
    error = {'exitCode'=>1}
    success = {'exit_code'=>0}
    [batch(error,success),batch(success,error),batch(error,error)].each do |history|
      assert_equal [1,'first_failure',1],Citron::LoopPolicy.resolve(history)
      assert_equal [2,'tool_failure',2],Citron::LoopPolicy.resolve(history*2)
      assert_equal 3,attempts(history*3)
      assert_equal 0,attempts(history*3+batch(success))
    end
    other = batch(error)
    other.first['tool_calls'].first['function']['arguments'] = '{"command":"lint"}'
    assert_equal 1,attempts(batch(error)+other)
    assert_equal 2,attempts(batch(error)*3+other*2+batch(success))
  end

  def test_explicit_status_precedes_terminal_text
    assert_equal 0,attempts(batch({'content'=>'Command exited with code 2','isError'=>false}))
    assert_equal 1,attempts(batch({'content'=>'ok','success'=>false}))
    assert_equal 1,attempts(batch({'content'=>'{"exit_code":17}'}))
    assert_equal 1,attempts(batch({'content'=>'FAILED (failures=1)'}))
    assert_equal 1,attempts(batch({'content'=>'=== 1 failed, 2 passed in 0.21s ==='}))
    assert_equal 0,attempts(batch({'content'=>'0 failed, 1 passed'}))
    assert_equal 0,attempts(batch({'content'=>'{"success":false'}))
  end

  def test_ignore_unmatched_tool_results
    history = batch({'isError'=>true})
    history.last['tool_call_id'] = 'other'
    assert_equal 0,attempts(history)
    assert_equal 0,attempts(history.drop(1))
  end
end
