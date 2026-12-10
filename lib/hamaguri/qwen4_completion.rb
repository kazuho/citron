require_relative 'qwen4_prompt_graph'

module Hamaguri
  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def build_prompt_schedule
      super
      build_tail_schedules { super }
    end
  end
end
