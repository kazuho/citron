require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Hamaguri
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs seeded from the 7900 XTX Q4 width replay, including
      # drafting. Width five interpolates its neighbors; all widths learn online.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      attr_reader :shortened, :lengthened

      def initialize
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            bin = bucket(p)
            survival *= (@hits[bin]+6*p)/(@seen[bin]+6)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def observe(accepted,seconds)
        n = @selected.size
        unit = seconds/RELATIVE_COST.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || @unit*RELATIVE_COST.fetch(n)
    end

    def self.distribution(ids, logits, temp, top_p=1.0)
      peak = logits.max
      return {ids[logits.index(peak)]=>1.0} if temp.zero?
      values = logits.map { |v| Math.exp((v-peak)/temp) }
      limit = top_p*values.sum
      count = 0.0
      probs = {}
      ids.each_with_index do |id,i|
        probs[id] = values[i]
        count += values[i]
        break if count >= limit
      end
      probs.transform_values { |v| v/count }
    end

    def self.target(row,temp,top_p)
      ids, logits = row.unpack('L<e'*(row.bytesize/8)).each_slice(2).to_a.transpose
      distribution(ids,logits,temp,top_p)
    end

    def self.draw(dist,rng)
      r = rng.rand*dist.values.sum
      dist.each { |id,w| return id if (r-=w)<0 }
      dist.keys.last
    end

    def self.propose(handle,pos,anchor,width,temp,rng,min_confidence,adaptive=nil)
      raw = handle.lattice(pos,anchor)
      predecessor = 0
      proposals = []
      confidences = [] if adaptive
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        q = distribution(ids,logits,temp)
        if adaptive || min_confidence.positive?
          confidence = temp.zero? ? distribution(ids,logits,1.0).values.max : q.values.max
          break if !adaptive && confidence < min_confidence
          confidences << confidence if adaptive
        end
        id = draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
      end
      adaptive ? proposals.first(adaptive.choose(confidences,min_confidence)) : proposals
    end

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    def self.accept(proposals,rows,temp,top_p,rng)
      proposals.each_with_index do |(id,q),i|
        p = target(rows[i],temp,top_p)
        next if rng.rand*q.fetch(id)<p.fetch(id,0.0)
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,draw(residual,rng)]
      end
      [proposals.size,draw(target(rows.last,temp,top_p),rng)]
    end
  end
end
