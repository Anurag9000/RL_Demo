"""Policy rollout and recurrent PPO replay must use identical state semantics."""
import unittest
import numpy as np
import torch

from arguments import get_args
from rl.networks.model import Policy
from rl.networks.storage import RolloutStorage
from waffle_pi.spaces import spaces


class RecurrentPPOParityTests(unittest.TestCase):
    def test_reference_replay_matches_sampled_latent_and_value(self):
        self.check_replay(False)

    def test_masked_gru_replay_matches_sampled_latent_and_value(self):
        self.check_replay(True)

    def check_replay(self,masked_gru):
        args=get_args([])
        args.num_processes=4
        args.num_mini_batch=2
        args.num_steps=args.seq_length=4
        args.waffle_paper_policy_only=True
        args.masked_gru=masked_gru
        humans=4
        def box(shape):
            return spaces.Box(-np.inf,np.inf,shape=shape,dtype=np.float32)
        obs_spaces={'robot_node':box((1,7)), 'temporal_edges':box((1,2)),
                    'spatial_edges':box((humans,12)), 'visible_masks':box((humans,)),
                    'detected_human_num':box((1,))}
        action_space=box((2,))
        torch.manual_seed(901)
        model=Policy(obs_spaces,action_space,base='selfAttn_merge_srnn',base_kwargs=args)
        model.eval()
        storage=RolloutStorage(args.num_steps,args.num_processes,obs_spaces,action_space,
            args.human_node_rnn_size,args.human_human_edge_rnn_size,separate_rnn_masks=True)
        def observation(step):
            counts=torch.tensor([0,1,3,4]) if step%2==0 else torch.tensor([2,0,4,1])
            visible=torch.arange(humans)[None,:]<counts[:,None]
            return {'robot_node':torch.randn(4,1,7), 'temporal_edges':torch.randn(4,1,2),
                    'spatial_edges':torch.randn(4,humans,12), 'visible_masks':visible.float(),
                    'detected_human_num':counts.clamp_min(1).float()[:,None]}
        initial=observation(0)
        for key in initial:storage.obs[key][0].copy_(initial[key])
        storage.policy_masks[0].zero_()
        with torch.no_grad():
            for step in range(args.num_steps):
                obs={k:v[step] for k,v in storage.obs.items()}
                hidden={k:v[step] for k,v in storage.recurrent_hidden_states.items()}
                value,latent,logp,next_hidden=model.act(obs,hidden,storage.policy_masks[step])
                # Separate episode and policy resets include one perception-only
                # reset that must not alter the return/episode mask.
                episode=torch.ones(4,1);policy=torch.ones(4,1)
                if step==1:episode[0]=0.;policy[0]=0.;policy[2]=0.
                storage.insert(observation(step+1),next_hidden,latent,logp,value,
                               torch.zeros(4,1),episode,torch.ones(4,1),policy)
            for sample in storage.recurrent_generator(torch.zeros(4,4,1),2):
                obs,hidden,latent,old_value,_,masks,old_logp,_=sample
                value,logp,_,_=model.evaluate_actions(obs,hidden,masks,latent)
                torch.testing.assert_close(logp,old_logp,atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(value,old_value,atol=2e-5,rtol=2e-5)
        self.assertEqual(storage.masks[2,2].item(),1.)
        self.assertEqual(storage.policy_masks[2,2].item(),0.)


if __name__=='__main__':
    unittest.main()
