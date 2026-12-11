# Build the two-buffer variant of a word-addressed shader. Word bit 30
# selects model-wide scratch. Parameter tables retain their private binding.
require 'open3'

source, destination = ARGV
shader, status = Open3.capture2('spirv-dis', '--raw-id', source)
abort 'spirv-dis failed' unless status.success?
def id_for(shader, definition)
  shader[/^\s*(%\d+) = #{definition}$/, 1]
end
uint = id_for(shader, /OpTypeInt 32 0/)
arrays = shader.scan(/^\s*(%\d+) = OpTypeRuntimeArray #{uint}$/).flatten
block = shader.scan(/^\s*(%\d+) = OpTypeStruct (%\d+)$/).find do |type,array|
  arrays.include?(array) && !shader.match?(/OpMemberDecorate #{type} 0 NonWritable$/)
end&.first
pointer = block && id_for(shader, /OpTypePointer StorageBuffer #{block}/)
arena = pointer && id_for(shader, /OpVariable #{pointer} StorageBuffer/)
abort "No word arena in #{source}" unless arena && shader.match?(/OpDecorate #{arena} Binding 0$/)
two = id_for(shader, /OpConstant #{uint} 2/) || '%workspace_two'
declarations = +""
declarations << "%workspace_two = OpConstant #{uint} 2\n" if two == '%workspace_two'
declarations << "%workspace_shift = OpConstant #{uint} 30\n%workspace_mask = OpConstant #{uint} 1073741823\n"
declarations << "%workspace_array = OpTypeArray #{block} #{two}\n%workspace_ptr = OpTypePointer StorageBuffer %workspace_array\n"
# Place the new declarations after the original constants, before any functions.
shader.sub!(/^\s*#{arena} = OpVariable #{pointer} StorageBuffer\n/, "\n")
shader.sub!(/^\s*%\d+ = OpFunction /) { declarations + "#{arena} = OpVariable %workspace_ptr StorageBuffer\n" + $& }
# Follow affine address calculations back to a tensor operand. Each listed
# kernel uses data-dependent indices as offsets within that tensor. At graph
# creation, specialize the descriptor for fields with a fixed storage class
# across all recorded invocations of the pipeline.
name = File.basename(source,'.spv')
fields = case name
         when /panel|segment_prompt|routed_wmma|projection.*_prompt|tile_matvec|tile_prompt|verify[24]|verify_partial|expert_prompt|iq4_matrix/
           [0,1,2,4,5,6,7,8,10]
         when /recurrent_pack/ then [0,1,3]
         when /mixer_down/ then [0,2,3]
         when /combine_norm/ then [0,1,2,3,5,6]
         when /hc_wmma/ then [0,1,2,6,7,10]
         when /dense_wmma|small_wmma/ then [0,1,2,6,7]
         when /sparse_gated/ then [0,3,4,5,6]
         when /sparse_matrix_end/ then [0,1,2,3]
         when /sparse_matrix/ then [0,3,4,5]
         when /sparse_qk|sparse_value/ then [0,1,2,3,4]
         when /sparse_end/ then [0,1,2]
         when /scores_prompt|scores_short|scores_matrix|norm_prepare|norm_decode/ then [0,1,2,3]
         when /transpose_input/ then [0]
         when /delta_wave|delta_prompt|verify_delta/ then [0,1,2,3,7,8]
         when /ffn_plan/ then [0,1,2]
         when /ffn_(?:reuse_)?gate/ then [0,1,2,3,4,7,8,10,11,12]
         when /ffn_(?:verify_)?down/ then [0,1,2,3,4,6,8,9,10,11]
         when /ffn_(?:verify_)?input/ then [0,1,2,3,4]
         else []
         end
defs = shader.scan(/^\s*(%\d+) = (Op\w+)([^\n]*)/).to_h { |id,op,args| [id,[op,*args.split]] }
push = defs.key(defs.values.find { |op,_,storage| op=='OpVariable' && storage=='PushConstant' })
roots = {}
origin = lambda do |id|
  return roots[id] if roots.key?(id)
  roots[id] = :unknown
  op,_,a,b = defs[id]
  roots[id] = case op
              when 'OpLoad'
                access,_,base,member = defs[a]
                field = defs.dig(member,2)&.to_i if access=='OpAccessChain' && base==push
                field && fields.include?(field) ? field : nil
              when 'OpIAdd','OpISub'
                x,y = origin.call(a),origin.call(b)
                if y.nil?
                  x
                elsif x.nil? && op=='OpIAdd'
                  y
                else
                  :unknown
                end
              when 'OpBitcast','OpCopyObject' then origin.call(a)
              when 'OpPhi','OpSelect' then :unknown
              else nil
              end
end
zero = id_for(shader,/OpConstant #{uint} 0/)
one = id_for(shader,/OpConstant #{uint} 1/)
bool = id_for(shader,/OpTypeBool/) || '%workspace_bool'
spec = +""
unless zero
  zero = '%ws_zero'
  spec << "#{zero} = OpConstant #{uint} 0\n"
end
unless one
  one = '%ws_one'
  spec << "#{one} = OpConstant #{uint} 1\n"
end
spec << "%workspace_bool = OpTypeBool\n" if bool=='%workspace_bool'
spec << "%ws_private = OpSpecConstant #{uint} 0\n%ws_shared = OpSpecConstant #{uint} 0\n"
fields.each do |i|
  bit = 1 << i
  spec << "%ws_bit#{i} = OpConstant #{uint} #{bit}\n"
  spec << "%ws_p#{i} = OpSpecConstantOp #{uint} BitwiseAnd %ws_private %ws_bit#{i}\n"
  spec << "%ws_s#{i} = OpSpecConstantOp #{uint} BitwiseAnd %ws_shared %ws_bit#{i}\n"
  spec << "%ws_in_private#{i} = OpSpecConstantOp #{bool} INotEqual %ws_p#{i} #{zero}\n"
  spec << "%ws_in_shared#{i} = OpSpecConstantOp #{bool} INotEqual %ws_s#{i} #{zero}\n"
end
shader.sub!(/^\s*%\d+ = OpFunction /) { spec+$& }
annotations = +"OpDecorate %ws_private SpecId 2\nOpDecorate %ws_shared SpecId 3\n"
count = 0
shader.gsub!(/^(\s*)(%\d+) = OpAccessChain (%\d+) #{arena} (%\d+) (%\d+)$/) do
  indent, result, type, member, index = Regexp.last_match.captures
  count += 1
  selector = "%workspace_slot_#{count}"
  offset = "%workspace_offset_#{count}"
  annotations << "OpDecorate #{result} NonUniform\n"
  code = "#{indent}#{selector} = OpShiftRightLogical #{uint} #{index} %workspace_shift\n" +
         "#{offset} = OpBitwiseAnd #{uint} #{index} %workspace_mask\n"
  if (field=origin.call(index)).is_a?(Integer) && zero && one
    code << "%ws_fallback_#{count} = OpSelect #{uint} %ws_in_private#{field} #{zero} #{selector}\n"
    code << "%ws_known_#{count} = OpSelect #{uint} %ws_in_shared#{field} #{one} %ws_fallback_#{count}\n"
    selector = "%ws_known_#{count}"
  end
  code+"#{result} = OpAccessChain #{type} #{arena} #{selector} #{member} #{offset}"
end
abort "No word accesses in #{source}" if count.zero?
shader.sub!(/^\s*OpCapability Shader$/, "OpCapability Shader\nOpCapability ShaderNonUniform\nOpCapability StorageBufferArrayNonUniformIndexing")
shader.sub!(/^\s*OpDecorate /) { annotations + $& }
version = shader[/^; Version: ([\d.]+)/, 1]
IO.popen(['spirv-as', '--target-env', "spv#{version}", '-o', destination, '-'], 'w') { |io| io.write(shader) }
abort 'spirv-as failed' unless $?.success?
