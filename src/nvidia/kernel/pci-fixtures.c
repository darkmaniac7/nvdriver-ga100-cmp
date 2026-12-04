#define NV_RS_PCI_HOST_FIXTURE
#include "../../../kernel-open/nvidia/pci_adapter.c"
#include "../../../kernel-open/nvidia/rmapi_bar1_rule.h"
#include <stdio.h>
static struct pci_driver own={"nvidia_rs"},other={"nvidia"};
static unsigned int checks;
#define CHECK(v) do{assert(v);checks++;}while(0)
static struct pci_dev initial(void){struct pci_dev p={0};p.driver=&own;p.vendor=0x10de;p.class=0x030200;p.references=1;p.start=0x100000;p.length=sizeof mmio;p.flags=IORESOURCE_MEM;return p;}
static void clean(struct pci_dev*p){CHECK(p->references==1&&p->enables==0&&p->region==0&&p->mappings==0&&allocations==0);}
int main(void){
 /* F18: nv_rs_rmapi_gpu_bar1 answers a live node, and a node being removed while its device is still
  * present (its session-end unload scrub needs BAR1); never a node .shutdown took down, nor a device that is gone. */
 CHECK(nv_rs_rmapi_bar1_node_usable(1,0,0)&&nv_rs_rmapi_bar1_node_usable(1,1,0)&&nv_rs_rmapi_bar1_node_usable(0,1,1));
 CHECK(!nv_rs_rmapi_bar1_node_usable(0,0,0)&&!nv_rs_rmapi_bar1_node_usable(0,0,1)&&!nv_rs_rmapi_bar1_node_usable(0,1,0));
 struct pci_dev p=initial();struct nv_rs_pci *lease=(void*)1;current=&p;(void)current;
 p.driver=&other;CHECK(nv_rs_pci_open(&p,&lease)==-EPERM&&lease==NULL);clean(&p);
 p=initial();p.class=0x030100;CHECK(nv_rs_pci_open(&p,&lease)==-ENODEV);clean(&p);
 p=initial();p.length=0xa00;CHECK(nv_rs_pci_open(&p,&lease)==-ENXIO);clean(&p);
 for(fail_at=1;fail_at<=5;fail_at++){p=initial();lease=(void*)1;CHECK(nv_rs_pci_open(&p,&lease)!=0&&lease==NULL);clean(&p);}fail_at=0;
 p=initial();CHECK(!nv_rs_pci_open(&p,&lease));CHECK(p.references==2&&p.region&&p.enables==1&&p.mappings==1);CHECK(p.dev.mask==UINT32_MAX);
 struct pci_dev second=initial();second.bus=2;
 struct nv_rs_pci *second_lease=NULL;
 CHECK(!nv_rs_pci_open(&second,&second_lease));
 unsigned long first_flags=nv_rs_pci_timer_irq_lock(lease);
 CHECK(lease->timer_irq.held&&!second_lease->timer_irq.held);
 unsigned long fifo_flags=nv_rs_pci_fifo_irq_lock(lease);
 CHECK(lease->fifo_irq.held&&!second_lease->fifo_irq.held);
 nv_rs_pci_fifo_irq_unlock(lease,fifo_flags);
 CHECK(!lease->fifo_irq.held&&lease->timer_irq.held);
 unsigned long second_flags=nv_rs_pci_timer_irq_lock(second_lease);
 nv_rs_pci_timer_irq_unlock(lease,first_flags);
 CHECK(!lease->timer_irq.held&&second_lease->timer_irq.held);
 nv_rs_pci_timer_irq_unlock(second_lease,second_flags);
 CHECK(!second_lease->timer_irq.held);
 /* GSP boot latch: starts clear, per BDF, first errno sticks, non-negative becomes -EIO. */
 CHECK(!nv_rs_pci_boot_dead_err(second_lease)&&!nv_rs_pci_boot_dead_err(lease));
 nv_rs_pci_mark_boot_dead(second_lease,0);CHECK(nv_rs_pci_boot_dead_err(second_lease)==-EIO);
 nv_rs_pci_mark_boot_dead(second_lease,-ENODEV);CHECK(nv_rs_pci_boot_dead_err(second_lease)==-EIO);
 CHECK(!nv_rs_pci_boot_dead_err(lease));CHECK(nv_rs_pci_boot_dead_err(NULL)==-ENODEV);nv_rs_pci_mark_boot_dead(NULL,-EIO);
 nv_rs_pci_put(second_lease);
 nv_rs_pci_clear_needs_flr_bdf(&second);
 CHECK(second.references==1&&!second.enables&&!second.region&&!second.mappings&&allocations==1);
 u64 mapped=1,physical=2,extent=3;
 CHECK(!nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent));
 CHECK(mapped==(u64)(unsigned long)mmio&&physical==p.start&&extent==p.length);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(nv_rs_pci_bar0_info(lease,NULL,&physical,&extent)==-EINVAL);
 CHECK(nv_rs_pci_bar0_info(NULL,&mapped,&physical,&extent)==-EINVAL);
 p.disconnected=true;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);p.disconnected=false;
 /* Lookup never acquires resources or changes another driver's device. */
 struct pci_dev target=initial();target.driver=&other;target.domain=0x12345;target.bus=255;target.slot=31;target.function=7;lookup_device=&target;
 bool present=true;unsigned int queries=lookup_calls;
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);
 CHECK(target.references==1&&lookup_gets==1&&lookup_puts==1&&target.enables==0&&target.region==0&&target.mappings==0&&target.driver==&other);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,6,&present)&&!present);CHECK(lookup_calls==queries+2&&lookup_gets==1&&lookup_puts==1);
 target.disconnected=true;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&!present);CHECK(target.references==1&&lookup_gets==lookup_puts);target.disconnected=false;
 queries=lookup_calls;
 const u32 bad[][4]={{0x80000000u,0,0,0},{UINT32_MAX,0,0,0},{0,256,0,0},{0,0,32,0},{0,0,0,8}};
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++){present=true;CHECK(nv_rs_pci_function_present(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],&present)==-EINVAL&&!present);}
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_function_present(lease,0,0,0,0,NULL)==-EINVAL);CHECK(nv_rs_pci_function_present(NULL,0,0,0,0,&present)==-EINVAL&&!present);
 target.domain=INT_MAX;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);CHECK(target.references==1&&lookup_gets==lookup_puts);
 /* Config reads are separate from presence and preserve absent/error values. */
 u32 cfg=0;config_space[0xffc/4]=UINT32_MAX;
 CHECK(!nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0xffc,&cfg)&&cfg==UINT32_MAX);
 CHECK(target.references==1&&lookup_gets==lookup_puts&&config_reads==1);
 cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,6,0,&cfg)==-ENOENT&&cfg==0);
 target.disconnected=true;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-ENODEV&&cfg==0);target.disconnected=false;
 config_read_error=0x86;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-EIO&&cfg==0);config_read_error=0;
 CHECK(target.references==1&&lookup_gets==lookup_puts);
 queries=lookup_calls;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,1,&cfg)==-EINVAL);CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0x1000,&cfg)==-ERANGE);
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++)CHECK(nv_rs_pci_read_config32(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],0,&cfg)==-EINVAL);
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_read_config32(lease,0,0,0,0,0,NULL)==-EINVAL);
 CHECK(!mmio_reads&&!mmio_writes&&target.enables==0&&target.region==0&&target.mappings==0);
 /* Looking up our own owned device balances its extra temporary reference too. */
 lookup_device=&p;CHECK(!nv_rs_pci_function_present(lease,0,0,0,0,&present)&&present);CHECK(p.references==2);
 lookup_device=NULL;
 u32 v=0xabcdef;CHECK(nv_rs_pci_read32(lease,1,&v)==-EINVAL&&v==0xabcdef);CHECK(nv_rs_pci_read32(lease,sizeof mmio,&v)==-ERANGE);
 CHECK(!nv_rs_pci_write32(lease,4,0x12345678));CHECK(!nv_rs_pci_read32(lease,4,&v)&&v==0x12345678);CHECK(!nv_rs_pci_flush32(lease,4,&v));
 CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);CHECK(nv_rs_pci_dma_acquire(lease,32)==-EBUSY);CHECK(p.dev.mask==((1ULL<<48)-1));
 nv_rs_pci_dma_release(lease);CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);nv_rs_pci_dma_release(lease);CHECK(!nv_rs_pci_negotiate_dma(lease,32));
 CHECK(nv_rs_pci_negotiate_dma(lease,0)==-EINVAL);CHECK(nv_rs_pci_negotiate_dma(lease,65)==-EINVAL);
 CHECK(!nv_rs_pci_bus_master(lease,true)&&p.master);CHECK(!nv_rs_pci_bar1_map(lease,0,4096));CHECK(!nv_rs_pci_bar2_map(lease,4096));CHECK(p.mappings==3);
 /* IRQ-context BAR0 accesses run inside one balanced RCU read-side section each. */
 unsigned int in_rcu=rcu_mmio;
 CHECK(!nv_rs_pci_read32_irq(lease,4,&v)&&v==0x12345678&&rcu_mmio==in_rcu+1&&!rcu_readers);
 CHECK(!nv_rs_pci_write32_irq(lease,8,0x55)&&mmio[2]==0x55&&rcu_mmio==in_rcu+2&&!rcu_readers);
 CHECK(nv_rs_pci_read32_irq(lease,sizeof mmio,&v)==-ERANGE&&!rcu_readers);
 unsigned int grace=rcu_grace_periods;
 CHECK(nv_rs_pci_get(lease));nv_rs_pci_mark_removed(lease);CHECK(nv_rs_pci_is_removed(lease));
 /* BAR0 is unmapped last, and only after a grace period, so an IRQ handler already inside its access finishes on the live mapping first. */
 CHECK(rcu_grace_periods==grace+1&&unmap_grace_period==rcu_grace_periods&&!rcu_readers);
 /* A GSP teardown that keeps its DMA set retires the device after remove too; the latch stays readable while the kref is held. */
 nv_rs_pci_mark_boot_dead(lease,-EIO);CHECK(nv_rs_pci_boot_dead_err(lease)==-EIO);
 /* Remove must synchronously release BAR0/1/2 mappings, BAR0 region, bus master, and enable state even while a leaked DMA kref keeps struct pci_dev alive. */
 CHECK(p.references==2&&p.region==0&&p.mappings==0&&p.enables==0&&!p.master);
 /* Idempotent second mark_removed and unmap calls must not double-release. */
 nv_rs_pci_mark_removed(lease);nv_rs_pci_bar1_unmap(lease);nv_rs_pci_bar2_unmap(lease);
 CHECK(p.references==2&&p.region==0&&p.mappings==0&&p.enables==0&&!p.master&&rcu_grace_periods==grace+1);
 CHECK(nv_rs_pci_read32(lease,0,&v)==-ENODEV);CHECK(nv_rs_pci_write32(lease,0,0)==-ENODEV);CHECK(nv_rs_pci_read32_irq(lease,0,&v)==-ENODEV&&!rcu_readers);CHECK(nv_rs_pci_write32_irq(lease,0,0)==-ENODEV&&!rcu_readers&&rcu_mmio==in_rcu+2);CHECK(nv_rs_pci_dma_acquire(lease,32)==-ENODEV);CHECK(nv_rs_pci_bus_master(lease,true)==-ENODEV);
 queries=lookup_calls;present=true;CHECK(nv_rs_pci_function_present(lease,0,0,0,0,&present)==-ENODEV&&!present&&lookup_calls==queries);
 mapped=11;physical=22;extent=33;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);
 CHECK(mapped==11&&physical==22&&extent==33);
 /* Dropping driver lease while leaked DMA kref remains leaves pci_dev pinned and BAR0 already free so another driver can re-claim region 0 immediately. */
 nv_rs_pci_put(lease);CHECK(p.references==2&&p.region==0&&p.mappings==0&&p.enables==0&&!p.master);
 CHECK(!pci_request_region(&p,0,"nvidia"));pci_release_region(&p,0);
 /* Final kref drop only releases struct pci_dev and frees wrapper without double-unmap/release. */
 nv_rs_pci_put(lease);clean(&p);CHECK(!p.master);CHECK(warnings==0);
 /* Problem #4: Module-global per-BDF needs_flr survives remove/release and refuses re-open on the same BDF until FLR clears it, while leaving other BDFs unaffected. */
 CHECK(nv_rs_pci_needs_flr_bdf(&p)==-EIO);
 CHECK(nv_rs_pci_open(&p,&lease)==-EIO&&lease==NULL&&p.enables==0&&p.region==0&&p.mappings==0);
 struct pci_dev p2={.driver=&own,.vendor=0x10de,.class=0x030200,.domain=0,.bus=1,.slot=0,.function=0,.references=1,.start=0x200000,.length=sizeof mmio,.flags=IORESOURCE_MEM};
 CHECK(!nv_rs_pci_needs_flr_bdf(&p2)&&!nv_rs_pci_open(&p2,&lease)&&lease!=NULL&&!nv_rs_pci_boot_dead_err(lease));
 nv_rs_pci_mark_needs_flr(lease,-EBUSY);CHECK(nv_rs_pci_boot_dead_err(lease)==-EBUSY&&nv_rs_pci_needs_flr_bdf(&p2)==-EBUSY);
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&p2);
 CHECK(nv_rs_pci_open(&p2,&lease)==-EBUSY&&lease==NULL);
 nv_rs_pci_clear_needs_flr_bdf(&p);CHECK(!nv_rs_pci_needs_flr_bdf(&p));
 CHECK(!nv_rs_pci_open(&p,&lease)&&lease!=NULL&&!nv_rs_pci_boot_dead_err(lease));
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&p);
 nv_rs_pci_clear_needs_flr_bdf(&p2);CHECK(!nv_rs_pci_needs_flr_bdf(&p2));

 /* Finding #4: BOOT_42 arch decode (bits 29:24) for Hopper+/Blackwell vs GA100/Ada/invalid. */
 CHECK(nv_rs_boot42_is_hopper_plus(0x1b2a1000u)); /* GB202 */
 CHECK(nv_rs_boot42_is_hopper_plus(0x180000a1u)); /* GH100 */
 CHECK(nv_rs_boot42_is_hopper_plus(0x1a0000a1u)); /* GB100 */
 CHECK(nv_rs_boot42_is_hopper_plus(0x1c0000a1u)); /* Rubin */
 CHECK(!nv_rs_boot42_is_hopper_plus(0x170000a1u)); /* GA100 */
 CHECK(!nv_rs_boot42_is_hopper_plus(0x192000a1u)); /* AD102 */
 CHECK(!nv_rs_boot42_is_hopper_plus(0u));
 CHECK(!nv_rs_boot42_is_hopper_plus(0xffffffffu));
 CHECK(!nv_rs_boot42_is_hopper_plus(0xbadf0200u));

 /* N1 + N2 + N3 + N5 + L3 + F1 Option (b): Hopper+ probe/remove FLR gating, timing, and module ref. */
 struct pci_dev hp={.driver=&own,.vendor=0x10de,.class=0x030200,.domain=0,.bus=4,.slot=1,.function=0,.references=1,.start=0x40000000,.length=0x1000000,.flags=IORESOURCE_MEM};
 mock_flr_calls=0;mock_save_calls=0;mock_restore_calls=0;mock_module_refs=0;
 mock_cfg2b8=0;mock_fsp_done=0xffu;mock_wpr2_hi=0;mock_post_flr_active=false;hopper_probe_flr=false;

 /* N1: Unmarked healthy Hopper+ probe NEVER runs FLR (0 FLRs on clean loads). */
 mmio[0xa00/4]=0x1b2a1000u;
 CHECK(nv_rs_pci_probe_prepare(&hp)==0&&mock_flr_calls==0&&mock_module_refs==0&&hp.enables==0&&hp.mappings==0);

 /* Invalid / SEC_FAULT BOOT_42 refuses unmarked probe immediately with ZERO FLR attempts. */
 mmio[0xa00/4]=0xbadf0200u;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-ENODEV&&mock_flr_calls==0&&hp.enables==0&&hp.mappings==0);
 mmio[0xa00/4]=0xffffffffu;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-ENODEV&&mock_flr_calls==0&&hp.enables==0&&hp.mappings==0);

 /* F1 Option (b): Marking a Hopper+ BDF pins THIS_MODULE (mock_module_refs==1); default hopper_probe_flr=0 refuses probe with ZERO FLR. */
 mmio[0xa00/4]=0x1b2a1000u;
 nv_rs_pci_mark_needs_flr_bdf_flags(&hp,-EIO,true);
 CHECK(nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1);
 CHECK(nv_rs_pci_probe_prepare(&hp)==-EIO&&mock_flr_calls==0&&mock_module_refs==1&&hp.enables==0&&hp.mappings==0);

 /* N2 pre-FLR checks when hopper_probe_flr=1: BAR firewall engaged (0x2B8 bit 24) refuses FLR with ZERO BAR0 reads. */
 hopper_probe_flr=true;
 mock_cfg2b8=(1u<<24);unsigned int reads_before=mmio_reads;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-EIO&&mock_flr_calls==0&&mmio_reads==reads_before&&mock_module_refs==1&&hp.enables==0&&hp.mappings==0);
 /* Pre-FLR FSP_BOOT_DONE != 0xff refuses FLR and keeps mark + module ref. */
 mock_cfg2b8=0;mock_fsp_done=0x01u;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-EIO&&mock_flr_calls==0&&mock_module_refs==1&&hp.enables==0&&hp.mappings==0);

 /* Failed pcie_reset_flr still sleeps >= 2000 ms floor before returning and keeps mark + module ref. */
 mock_fsp_done=0xffu;mock_flr_rc=-EIO;mock_flr_clears_gate=false;mock_slept_ms=0;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-EIO&&mock_flr_calls==1&&mock_save_calls==1&&mock_restore_calls==1);
 CHECK(mock_slept_ms>=NV_RS_FLR_FLOOR_MS&&nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1&&hp.enables==0&&hp.mappings==0);

 /* N1: Post-FLR BAR firewall timeout sleeps >= 2500 ms and performs ZERO post-FLR BAR0 reads. */
 mock_flr_rc=0;mock_post_flr_active=false;mock_cfg2b8=0;mock_cfg2b8_during_poll=(1u<<24);mock_cfg2b8_ready_after=999;mock_slept_ms=0;
 CHECK(nv_rs_pci_probe_prepare(&hp)==-EIO&&mock_slept_ms>=NV_RS_FLR_FLOOR_MS+NV_RS_FLR_FW_BUDGET_MS);
 CHECK(mock_bar0_read_min_slept_ms==UINT64_MAX&&nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1);
 mock_cfg2b8_ready_after=0;

 /* N1: Full post-FLR sequence: 2000 ms floor -> VID poll -> 0x2B8 poll -> FSP_BOOT_DONE polls THROUGH 0xbadf0200 to 0xff -> BOOT_42 + WPR2_HI -> clears mark & releases module ref! */
 mock_post_flr_active=false;mock_cfg2b8=0;mock_fsp_done=0xffu;mock_wpr2_hi=0x17e49200u;
 mock_vid_ready_after=2;mock_cfg2b8_ready_after=2;mock_fsp_transient=0xbadf0200u;mock_fsp_ready_after=3;
 mock_flr_clears_gate=true;mock_post_flr_boot42=0x1b2a1000u;mock_slept_ms=0;
 CHECK(nv_rs_pci_probe_prepare(&hp)==0&&nv_rs_pci_needs_flr_bdf(&hp)==0&&mock_module_refs==0);
 CHECK(mock_slept_ms>=NV_RS_FLR_FLOOR_MS&&mock_bar0_read_min_slept_ms>=NV_RS_FLR_FLOOR_MS);
 CHECK(mock_vid_reads==3&&mock_cfg2b8_reads==3&&mock_fsp_reads==4&&hp.enables==0&&hp.mappings==0);
 mock_flr_clears_gate=false;mock_post_flr_boot42=0;mock_vid_ready_after=0;mock_cfg2b8_ready_after=0;mock_fsp_ready_after=0;mock_fsp_transient=0;mock_post_flr_active=false;hopper_probe_flr=false;

 /* N3: reset_done is log-only and NEVER clears a needs_flr mark (Hopper+ or GA100), with zero BAR0 reads. */
 CHECK(!nv_rs_pci_open(&hp,&lease)&&lease!=NULL);
 nv_rs_pci_set_hopper_plus(lease,true);
 nv_rs_pci_mark_boot_dead(lease,-EIO);
 CHECK(nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1);
 reads_before=mmio_reads;
 nv_rs_pci_log_reset_done(lease);
 CHECK(nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1&&mmio_reads==reads_before);

 /* L3: Remove-time FLR skips while any IRQ vector is still requested. */
 unsigned int flrs_before=mock_flr_calls;
 nv_rs_pci_irq_inc(lease);
 CHECK(nv_rs_pci_flr_and_gate_if_marked(lease)==-EBUSY&&mock_flr_calls==flrs_before&&nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&lease->bar0!=NULL);
 nv_rs_pci_irq_dec(lease);

 /* L3: Failed remove-time post-FLR gate keeps p->bar0 NULL (never republished), keeps needs_flr + module ref, and mark_removed still cleanly unmaps BAR0. */
 mock_post_flr_active=false;mock_cfg2b8=0;mock_fsp_done=0xffu;mock_flr_rc=0;mock_flr_clears_gate=false;mock_wpr2_hi=0x17e49200u;mock_slept_ms=0;
 CHECK(nv_rs_pci_flr_and_gate_if_marked(lease)==-EBUSY&&lease->bar0==NULL&&lease->pending_unmap_bar0!=NULL);
 CHECK(mock_slept_ms>=NV_RS_FLR_FLOOR_MS&&nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1);
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&hp);
 /* Clear mark via passing remove-time FLR on a fresh binding. */
 nv_rs_pci_clear_needs_flr_bdf(&hp);CHECK(mock_module_refs==0);
 CHECK(!nv_rs_pci_open(&hp,&lease)&&lease!=NULL);
 nv_rs_pci_set_hopper_plus(lease,true);
 nv_rs_pci_mark_needs_flr(lease,-EIO);CHECK(nv_rs_pci_needs_flr_bdf(&hp)==-EIO&&mock_module_refs==1);
 mock_post_flr_active=false;mock_cfg2b8=0;mock_fsp_done=0xffu;mock_wpr2_hi=0x17e49200u;mock_flr_rc=0;
 mock_flr_clears_gate=true;mock_post_flr_boot42=0x1b2a1000u;mock_fsp_ready_after=1;mock_fsp_transient=0;mock_slept_ms=0;
 CHECK(nv_rs_pci_flr_and_gate_if_marked(lease)==0&&lease->bar0!=NULL&&nv_rs_pci_needs_flr_bdf(&hp)==0&&mock_module_refs==0);
 CHECK(mock_slept_ms>=NV_RS_FLR_FLOOR_MS&&mock_bar0_read_min_slept_ms>=NV_RS_FLR_FLOOR_MS);
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&hp);
 mock_flr_clears_gate=false;mock_post_flr_boot42=0;mock_fsp_ready_after=0;mock_post_flr_active=false;

 /* N5 + L5: Pre-Hopper (GA100) NEVER runs driver FLR in probe OR remove, never pins THIS_MODULE, and reset_done keeps its mark. */
 struct pci_dev ga={.driver=&own,.vendor=0x10de,.class=0x030200,.domain=0,.bus=5,.slot=0,.function=0,.references=1,.start=0x50000000,.length=0x1000000,.flags=IORESOURCE_MEM};
 mmio[0xa00/4]=0x170000a1u;flrs_before=mock_flr_calls;
 CHECK(nv_rs_pci_probe_prepare(&ga)==0&&mock_flr_calls==flrs_before&&ga.enables==0&&ga.mappings==0);
 CHECK(!nv_rs_pci_open(&ga,&lease)&&lease!=NULL);
 nv_rs_pci_set_hopper_plus(lease,false);
 nv_rs_pci_mark_boot_dead(lease,-EIO);
 CHECK(nv_rs_pci_needs_flr_bdf(&ga)==-EIO&&mock_module_refs==0);
 nv_rs_pci_log_reset_done(lease);
 CHECK(nv_rs_pci_needs_flr_bdf(&ga)==-EIO);
 CHECK(nv_rs_pci_flr_and_gate_if_marked(lease)==0&&mock_flr_calls==flrs_before&&nv_rs_pci_needs_flr_bdf(&ga)==-EIO);
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&ga);
 CHECK(nv_rs_pci_probe_prepare(&ga)==-EIO&&mock_flr_calls==flrs_before&&ga.enables==0&&ga.mappings==0);
 /* S9: Pre-Hopper unbind/rebind stays refused on both probe_prepare (even with hopper_probe_flr=1)
  * and nv_rs_pci_open with zero driver FLR and zero module ref pins until module unload. */
 hopper_probe_flr=true;
 CHECK(nv_rs_pci_probe_prepare(&ga)==-EIO&&mock_flr_calls==flrs_before&&mock_module_refs==0&&ga.enables==0&&ga.mappings==0);
 CHECK(nv_rs_pci_open(&ga,&lease)==-EIO&&lease==NULL&&mock_flr_calls==flrs_before&&mock_module_refs==0);
 hopper_probe_flr=false;
 nv_rs_pci_clear_needs_flr_bdf(&ga);
 CHECK(nv_rs_pci_probe_prepare(&ga)==0&&ga.enables==0&&ga.mappings==0&&mock_module_refs==0);
 CHECK(!nv_rs_pci_open(&ga,&lease)&&lease!=NULL&&!nv_rs_pci_boot_dead_err(lease));
 nv_rs_pci_mark_removed(lease);nv_rs_pci_put(lease);clean(&ga);

 /* BAR1 mapping protection normalization and VMA read-only enforcement (rmapi_bar1_rule.h). */
 CHECK(nv_rs_rmapi_bar1_normalize_prot(0)==1);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(1)==1);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(2)==2);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(3)==3);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(0x100)==1);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(0x101)==1);
 CHECK(nv_rs_rmapi_bar1_normalize_prot(0x103)==3);
 CHECK(!nv_rs_rmapi_bar1_prot_writable(0));
 CHECK(!nv_rs_rmapi_bar1_prot_writable(1));
 CHECK(nv_rs_rmapi_bar1_prot_writable(2));
 CHECK(nv_rs_rmapi_bar1_prot_writable(3));
 {
  const unsigned long fake_read=0x1UL,fake_write=0x2UL,fake_shared=0x8UL,fake_maywrite=0x20UL;
  unsigned long base_flags=fake_read|fake_write|fake_shared|fake_maywrite;
  unsigned long ro_flags=nv_rs_rmapi_bar1_apply_vma_prot(1,base_flags,fake_write|fake_maywrite);
  unsigned long rw_flags=nv_rs_rmapi_bar1_apply_vma_prot(3,base_flags,fake_write|fake_maywrite);
  CHECK((ro_flags&(fake_write|fake_maywrite))==0&&(ro_flags&(fake_read|fake_shared))==(fake_read|fake_shared));
  CHECK(rw_flags==base_flags);
 }
 printf("{\"production_pci_mock_checks\":%u,\"physical_device_access\":false}\n",checks);return 0;
}
