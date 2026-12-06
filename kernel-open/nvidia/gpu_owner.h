/* SPDX-License-Identifier: GPL-2.0 */
#ifndef NV_RS_GPU_OWNER_H
#define NV_RS_GPU_OWNER_H
#include "gpu_bridge.h"
struct nv_rs_gpu_owner;
/* External GPU references pin module text; driver base refs do not. The final
 * put runs in active VFS/probe or exit-joined work context, which keeps current
 * callback code alive through the return after module_put. */
bool nv_rs_gpu_module_get(void);
void nv_rs_gpu_module_put(void);
int nv_rs_gpu_owner_queue_init(void);
/* Stop new owner creation first. Waits retained cleanup owners/timers, then
 * joins workers. Persistent cleanup errors deliberately prevent teardown. */
void nv_rs_gpu_owner_queue_destroy(void);
/* Takes the caller's PCI lease only on success; engine/IRQ state is quiescent. */
int nv_rs_gpu_owner_create(struct nv_rs_pci *, const struct nv_rs_probe_info *, struct nv_rs_gpu_owner **);
/* Exclusive probe owns a newly published owner through registration. */
int nv_rs_gpu_owner_register_open(struct nv_rs_gpu_owner *);
/* Process context only; retires the prepared registry key, then may sleep
 * waiting for a sequence mutex. Caller holds no lock a sequence needs.
 * No owner access after return. Hardware must already be quiescent. */
void nv_rs_gpu_owner_remove(struct nv_rs_gpu_owner *);
/* Caller holds registry/removal serialization until acquiring its Rust lease. */
void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *);
struct nv_rs_pci *nv_rs_gpu_owner_pci(struct nv_rs_gpu_owner *);
unsigned int nv_rs_gpu_owner_pending(void);
unsigned int nv_rs_gpu_owner_retries(void);
/* Requires a retained owner. Diagnostic for operation/removal waiters. */
unsigned int nv_rs_gpu_owner_waiters(struct nv_rs_gpu_owner *);
/* Opt-in persistent runtime bring-up lifecycle (`runtime_engines=1`). */
bool nv_rs_runtime_engines(void);
bool nv_rs_fsp_probe_only(void);
/* PCI IRQ arming (default on; pass live_pci_irq=0 to disable): GA100 0xB81000 MSI for GSP-RM GPUs, storm-guarded PGRAPH PMC IRQ for GV100. */
bool nv_rs_live_pci_irq(void);
bool nv_rs_unlock_ada_tensor(void);
bool nv_rs_dyn_bar1_p2p(void);
bool nv_rs_disable_ecc(void);
bool nv_rs_unpriv_profiling(void);
struct nv_rs_hbm_backoff_status {
    u32 enabled;
    u32 locked_out;
    u32 requested_ndiv;
    u32 active_ndiv;
    u32 active_mhz;
    u32 floor_ndiv;
    u32 attempts;
    u32 successes;
    u32 failures;
    u32 faults;
    u32 last_xid;
};
extern int nv_rs_ga100_hbm_apply_all(u32 requested_ndiv);
extern int nv_rs_ga100_hbm_apply_gpu(u32 gpu_id, u32 requested_ndiv);
extern int nv_rs_ga100_hbm_read_gpu(u32 gpu_id, u32 *out_ndiv, u32 *out_mhz);
extern int nv_rs_ga100_hbm_backoff_status(u32 gpu_id, struct nv_rs_hbm_backoff_status *out);
extern void nv_rs_ga100_hbm_backoff_worker(u32 gpu_id);
u32 nv_rs_ga100_hbm_ndiv(void);
bool nv_rs_ga100_hbm_ddll(void);
bool nv_rs_hbm_auto_backoff(void);
void nv_rs_ga100_hbm_clock_log(u32 gpu_id, u32 from_mhz, u32 to_mhz,
                               u32 from_ndiv, u32 to_ndiv, u32 active_ch);
void nv_rs_ga100_hbm_ddll_log(u32 gpu_id, u32 ddll_state, u32 st0, u32 st1);
void nv_rs_ga100_hbm_backoff_log(u32 gpu_id, u32 trigger_xid, u32 from_ndiv, u32 to_ndiv,
                                 u32 actual_ndiv, int err, u32 rollback_code, bool locked_out);
void nv_rs_ga100_hbm_warn_log(u32 gpu_id, u32 kind, u32 ndiv_a, u32 ndiv_b, int err);
int nv_rs_hbm_slot_register(u32 gpu_id);
int nv_rs_hbm_slot_lock(u32 gpu_id);
void nv_rs_hbm_slot_unlock(int slot);
void nv_rs_hbm_slot_drain(u32 gpu_id);
void nv_rs_hbm_slot_release(u32 gpu_id);
void nv_rs_hbm_slot_release_all(void);
void nv_rs_ga100_hbm_schedule_backoff(u32 gpu_id);
void nv_rs_ga100_hbm_cancel_backoff(u32 gpu_id);
void nv_rs_ga100_hbm_cancel_all_backoffs(void);
void nv_rs_hbm_wq_destroy(void);
bool nv_rs_ga100_late_pma(void);
u32 nv_rs_ga100_p2p_policy(void);
bool nv_rs_ga100_force_unsafe_p2p(void);
bool nv_rs_ga100_bar1_p2p(void);
bool nv_rs_gb202_bar1_p2p(void);
bool nv_rs_gsp_vmm_ipc(void);
void nv_rs_ga100_p2p_log(u32 event_code, u16 vendor, u16 device);
u32 nv_rs_force_p2p(void);
int nv_rs_gpu_owner_runtime_start(struct nv_rs_gpu_owner *owner);
void nv_rs_gpu_owner_runtime_stop(struct nv_rs_gpu_owner *owner);
void nv_rs_gpu_owner_mark_shutdown(struct nv_rs_gpu_owner *owner);
extern void nv_rs_gsp_mark_shutdown(u32 gpu_id);
void nv_rs_runtime_park(struct nv_rs_pci *pci);
bool nv_rs_runtime_park_unlocked(struct nv_rs_pci *pci);
int nv_rs_runtime_park_wait(struct nv_rs_pci *pci);
void nv_rs_runtime_gr_reset_complete(struct nv_rs_pci *pci, int rc);
int nv_rs_runtime_request_gr_reset(struct nv_rs_pci *pci);
void nv_rs_runtime_hshub_get_args(struct nv_rs_pci *pci, u32 *out_cfg4);
void nv_rs_runtime_hshub_complete(struct nv_rs_pci *pci, int rc);
int nv_rs_runtime_request_hshub_update(struct nv_rs_pci *pci, u32 cfg0, u32 cfg1, u32 cfg2, u32 cfg6);
u32 nv_rs_pci_gpu_id(struct nv_rs_pci *pci);
u16 nv_rs_pci_device_id(struct nv_rs_pci *pci);
#endif
