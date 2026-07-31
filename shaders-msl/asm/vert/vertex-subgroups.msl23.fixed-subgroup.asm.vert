OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformVote
OpCapability GroupNonUniformArithmetic
OpCapability GroupNonUniformBallot
OpCapability GroupNonUniformShuffle
OpCapability GroupNonUniformShuffleRelative
OpCapability GroupNonUniformClustered
OpCapability GroupNonUniformQuad
OpCapability GroupNonUniformRotateKHR
OpExtension "SPV_KHR_subgroup_rotate"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %per_vertex %subgroup_size %subgroup_local_id
OpMemberDecorate %per_vertex_type 0 BuiltIn Position
OpDecorate %per_vertex_type Block
OpDecorate %subgroup_size BuiltIn SubgroupSize
OpDecorate %subgroup_local_id BuiltIn SubgroupLocalInvocationId
%void = OpTypeVoid
%function_type = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%uint4 = OpTypeVector %uint 4
%float4 = OpTypeVector %float 4
%per_vertex_type = OpTypeStruct %float4
%output_per_vertex = OpTypePointer Output %per_vertex_type
%output_float4 = OpTypePointer Output %float4
%input_uint = OpTypePointer Input %uint
%per_vertex = OpVariable %output_per_vertex Output
%subgroup_size = OpVariable %input_uint Input
%subgroup_local_id = OpVariable %input_uint Input
%true = OpConstantTrue %bool
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%four = OpConstant %uint 4
%scope = OpConstant %uint 3
%float_zero = OpConstant %float 0
%float_one = OpConstant %float 1
%main = OpFunction %void None %function_type
%entry = OpLabel
%elect = OpGroupNonUniformElect %bool %scope
%all = OpGroupNonUniformAll %bool %scope %true
%any = OpGroupNonUniformAny %bool %scope %true
%sum = OpGroupNonUniformIAdd %uint %scope Reduce %one
%ballot = OpGroupNonUniformBallot %uint4 %scope %true
%ballot_x = OpCompositeExtract %uint %ballot 0
%shuffle = OpGroupNonUniformShuffle %uint %scope %one %zero
%shuffle_xor = OpGroupNonUniformShuffleXor %uint %scope %one %one
%shuffle_up = OpGroupNonUniformShuffleUp %uint %scope %one %one
%shuffle_down = OpGroupNonUniformShuffleDown %uint %scope %one %one
%clustered = OpGroupNonUniformIAdd %uint %scope ClusteredReduce %one %four
%quad_broadcast = OpGroupNonUniformQuadBroadcast %uint %scope %one %zero
%quad_swap = OpGroupNonUniformQuadSwap %uint %scope %one %zero
%rotate = OpGroupNonUniformRotateKHR %uint %scope %one %one
%rotate_clustered = OpGroupNonUniformRotateKHR %uint %scope %one %one %four
%size = OpLoad %uint %subgroup_size
%local_id = OpLoad %uint %subgroup_local_id
%elect_uint = OpSelect %uint %elect %one %zero
%all_uint = OpSelect %uint %all %one %zero
%any_uint = OpSelect %uint %any %one %zero
%add0 = OpIAdd %uint %sum %ballot_x
%add1 = OpIAdd %uint %add0 %shuffle
%add2 = OpIAdd %uint %add1 %shuffle_xor
%add3 = OpIAdd %uint %add2 %shuffle_up
%add4 = OpIAdd %uint %add3 %shuffle_down
%add5 = OpIAdd %uint %add4 %elect_uint
%add6 = OpIAdd %uint %add5 %all_uint
%add7 = OpIAdd %uint %add6 %any_uint
%add8 = OpIAdd %uint %add7 %size
%add9 = OpIAdd %uint %add8 %local_id
%add10 = OpIAdd %uint %add9 %clustered
%add11 = OpIAdd %uint %add10 %quad_broadcast
%add12 = OpIAdd %uint %add11 %quad_swap
%add13 = OpIAdd %uint %add12 %rotate
%add14 = OpIAdd %uint %add13 %rotate_clustered
%x = OpConvertUToF %float %add14
%position_value = OpCompositeConstruct %float4 %x %float_zero %float_zero %float_one
%position = OpAccessChain %output_float4 %per_vertex %zero
OpStore %position %position_value
OpReturn
OpFunctionEnd
