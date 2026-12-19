require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/prefix_store'

class PrefixStoreTest < Minitest::Test
  def setup
    @dir = Dir.mktmpdir
    @store = Citron::PrefixStore.new(@dir,'model A')
    @ids = Array.new(2048,12345)
    @data = [["\xff\x00\x01".b,'abc'],[['state'],[[123,456],true]],[0,2048,['draft']]]
    @layout = [[3,3],[5],[5]]
  end

  def teardown
    FileUtils.remove_entry_secure(@dir)
  end

  def entry(store:@store,ids:@ids,key:'session',passes:1,config:[256,1],layout:@layout)
    store.entry(ids,2048,key,passes,config,layout)
  end

  def test_restart_and_namespace_isolation
    assert entry.save(*@data)
    restart = Citron::PrefixStore.new(@dir,'model A')
    assert_equal @data,entry(store:restart,ids:@ids+[987]).load
    assert_nil entry(store:Citron::PrefixStore.new(@dir,'model B')).load
    assert_nil entry(ids:[9]+@ids.drop(1)).load
    assert_nil entry(key:nil).load
    assert_nil entry(config:[256,20]).load
    assert_nil entry(layout:[[2,4],[5],[5]]).load
    assert_nil entry(passes:2).load
    assert entry(passes:2).save(*@data)
    assert entry(key:'other').save(*@data)
    assert_nil entry.load
    assert_equal @data,entry(passes:2).load
    assert_equal 3,Dir.children(@dir).size
    assert_equal 0600,File.stat(entry.path).mode & 0777
    refute_includes File.binread(entry.path),'session'
    refute_includes File.binread(entry.path),'draft'
  end

  def test_corrupt_and_truncated_files_are_misses
    assert entry.save(*@data)
    raw = File.binread(entry.path)
    [0,33,46,raw.size-17,raw.size-1].each do |offset|
      changed = raw.dup
      changed.setbyte(offset,changed.getbyte(offset)^1)
      File.binwrite(entry.path,changed)
      assert_nil entry.load
    end
    File.binwrite(entry.path,raw[0...-1])
    assert_nil entry.load
    assert entry.save(*@data)
    assert_equal @data,entry.load
    File.chmod(0644,entry.path)
    assert_nil entry.load
    File.unlink(entry.path)
    File.symlink(File.join(@dir,'prefix.key'),entry.path)
    assert_nil entry.load
  end

  def test_limits_and_private_directory
    assert_nil @store.entry(@ids,1024,nil,1,[],@layout)
    assert_nil @store.entry(@ids,2049,nil,1,[],@layout)
    assert_nil entry(passes:3)
    assert_nil entry(layout:[[Citron::PrefixStore::MAX_BYTES],[1],[]])
    refute entry.save(['x'],@data[1],@data[2])
    File.chmod(0755,@dir)
    assert_raises(ArgumentError) { Citron::PrefixStore.new(@dir,'model A') }
  end

  def test_no_draft_and_multichunk_state
    bytes = 'x'*(Citron::PrefixStore::CHUNK+1)
    item = entry(layout:[[bytes.size],[1],[]])
    data = [[bytes],[['t'],[2,1]],nil]
    assert item.save(*data)
    assert_equal data,item.load
  end
end
