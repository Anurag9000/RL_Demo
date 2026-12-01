"""Policy-only empty-human attention must not depend on dummy coordinates."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from arguments import get_args
from rl.networks.selfAttn_srnn_temp_node import selfAttn_merge_SRNN


class EmptyHumanAttention(unittest.TestCase):
    def test_empty_dummy_does_not_affect_policy_but_visible_human_does(self):
        with patch.object(sys,'argv',['test']): args=get_args()
        args.num_processes=1;args.num_mini_batch=1;args.seq_length=1
        args.waffle_paper_policy_only=True
        torch.manual_seed(18)
        network=selfAttn_merge_SRNN({'spatial_edges':SimpleNamespace(shape=(2,12))},args)
        network.eval()
        def run(dummy,visible):
            obs={'robot_node':torch.zeros(1,1,7),'temporal_edges':torch.zeros(1,1,2),
                'spatial_edges':torch.full((1,2,12),float(dummy)),
                'visible_masks':torch.tensor([[visible,False]]),
                'detected_human_num':torch.ones(1,1)}
            hidden={'human_node_rnn':torch.zeros(1,1,args.human_node_rnn_size),
                    'human_human_edge_rnn':torch.zeros(1,1,args.human_human_edge_rnn_size)}
            with torch.no_grad():return network(obs,hidden,torch.ones(1,1),infer=True)[1]
        torch.testing.assert_close(run(0.,False),run(15.,False),atol=0.,rtol=0.)
        self.assertGreater(float(torch.max(torch.abs(run(0.,True)-run(15.,True)))),1e-6)
        args.waffle_paper_policy_only=False
        self.assertGreater(float(torch.max(torch.abs(run(0.,False)-run(15.,False)))),1e-6)

if __name__=='__main__':unittest.main()
