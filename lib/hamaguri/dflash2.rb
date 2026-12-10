require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Hamaguri
  module DFlash2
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

    def self.propose(handle,pos,anchor,width,temp,rng,min_confidence)
      raw = handle.lattice(pos,anchor)
      predecessor = 0
      proposals = []
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        q = distribution(ids,logits,temp)
        if min_confidence.positive?
          confidence = temp.zero? ? distribution(ids,logits,1.0).values.max : q.values.max
          break if confidence < min_confidence
        end
        id = draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
      end
      proposals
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
